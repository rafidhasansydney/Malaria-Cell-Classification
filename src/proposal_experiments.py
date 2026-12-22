"""Optional proposal experiments. Neither study selects the deployment model."""
import json
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from io import BytesIO

import numpy as np
from PIL import Image

from src.basic_cnn import make_dataset, MANIFEST_SHA256
from src.final_evaluation import make_eval_dataset, metrics_for, CHECKPOINTS, DEPLOYMENT_MODEL
from src.malaria_data import IMAGE_SIZE, SEED, sha256_file, write_csv


def run_resnet_baseline(rows, raw_dir, output_dir):
    """Adapted ResNet101 baseline, not a reconstruction of the paper's exact split."""
    import tensorflow as tf
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    train = make_dataset(rows, raw_dir, 'train', batch_size=32)
    val = make_dataset(rows, raw_dir, 'validation', batch_size=32)
    base = tf.keras.applications.ResNet101(weights='imagenet', include_top=False, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    base.trainable = False
    inp = tf.keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3))
    x = tf.keras.applications.resnet.preprocess_input(inp * 255.)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    pred = tf.keras.layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    model = tf.keras.Model(inp, pred)
    start = time.monotonic()
    histories = {}; checkpoints = []
    for stage, epochs, lr in [('head', 3, .0003), ('fine_tune', 7, .00003)]:
        if stage == 'fine_tune':
            base.trainable = True
            for i, layer in enumerate(base.layers):
                layer.trainable = i >= int(.7 * len(base.layers)) and not isinstance(layer, tf.keras.layers.BatchNormalization)
        model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='binary_crossentropy', metrics=['accuracy'])
        path = out / f'{stage}.weights.h5'
        history = model.fit(train, validation_data=val, epochs=epochs, callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(path), monitor='val_loss', save_best_only=True, save_weights_only=True),
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)], verbose=1)
        histories[stage] = {k: [float(v) for v in values] for k, values in history.history.items()}
        checkpoints.append((min(histories[stage]['val_loss']), stage, path))
        model.load_weights(path)
    best_loss, best_stage, path = min(checkpoints, key=lambda item: item[0])
    model.load_weights(path)
    test, test_rows = make_eval_dataset(rows, raw_dir)
    probs = model.predict(test, verbose=1).reshape(-1)
    write_csv(out/'resnet101_test_predictions.csv', [dict(path=r['path'], label=r['label'], probability=float(p)) for r,p in zip(test_rows,probs)], ['path','label','probability'])
    report = dict(model='ResNet101', manifest_sha256=MANIFEST_SHA256, test_images=len(test_rows), test_evaluated=True,
                  image_size=IMAGE_SIZE, parameters=model.count_params(), selected_stage=best_stage, min_val_loss=best_loss,
                  test_metrics=metrics_for([r['label'] for r in test_rows], probs), elapsed_seconds=time.monotonic()-start,
                  histories=histories, protocol='Adapted paper-style baseline: same locked data; ImageNet initialization; 3 frozen head epochs, 7 fine-tuning epochs max, LR 0.0003/0.00003, batch 32. Not exact replication or deployment candidate.')
    (out/'resnet101_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    # Keep large baseline weights only in the runtime, not the results archive.
    for _, _, p in checkpoints: p.unlink()
    return report


EXTERNAL_URL = 'https://data.broadinstitute.org/bbbc/BBBC041/malaria.zip'
POSITIVE = {'ring', 'trophozoite', 'schizont', 'gametocyte'}


def external_test(checkpoint, zip_path, output_dir):
    """Use annotated BBBC041 test crops only; no fine-tuning or threshold adjustment."""
    import tensorflow as tf
    if sha256_file(checkpoint) != CHECKPOINTS[DEPLOYMENT_MODEL]: raise ValueError('Wrong checkpoint')
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    zip_path = Path(zip_path)
    if not zip_path.exists():
        print('Downloading BBBC041 (~2.26 GB) ...')
        partial = zip_path.with_suffix('.part')
        urllib.request.urlretrieve(EXTERNAL_URL, partial)
        partial.replace(zip_path)
    model = tf.keras.models.load_model(checkpoint, compile=False)
    predictions, images, metadata = [], [], []
    skipped = {}
    def flush():
        if not images: return
        probs = model(tf.stack(images), training=False).numpy().reshape(-1)
        predictions.extend(dict(r, probability=float(p)) for r,p in zip(metadata, probs))
        images.clear(); metadata.clear()
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.namelist()
        ann = next(n for n in members if PurePosixPath(n).name == 'test.json')
        records = json.loads(archive.read(ann))
        for item in records:
            name = item['image']['pathname'].replace('\\', '/').lstrip('/')
            matches = [n for n in members if n == name or n.endswith('/'+name)]
            if len(matches) != 1: raise ValueError(f'Cannot uniquely locate image {name}')
            with Image.open(BytesIO(archive.read(matches[0]))) as image:
                rgb = image.convert('RGB')
                for index, obj in enumerate(item['objects']):
                    category = obj['category'].strip().lower()
                    if category not in POSITIVE and category != 'red blood cell':
                        skipped[category] = skipped.get(category, 0)+1; continue
                    box = obj['bounding_box']; lo, hi = box['minimum'], box['maximum']
                    x1,y1 = max(0,int(lo['c'])), max(0,int(lo['r']))
                    x2,y2 = min(rgb.width,int(hi['c'])), min(rgb.height,int(hi['r']))
                    if x2<=x1 or y2<=y1:
                        skipped['invalid_box'] = skipped.get('invalid_box',0)+1; continue
                    crop = np.asarray(rgb.crop((x1,y1,x2,y2)), dtype=np.float32)/255.
                    images.append(tf.image.resize_with_pad(crop, IMAGE_SIZE, IMAGE_SIZE, antialias=True))
                    metadata.append(dict(image=name, object_index=index, category=category, label=int(category in POSITIVE)))
                    if len(images)==32: flush()
        flush()
    report = dict(dataset='BBBC041', source=EXTERNAL_URL, archive_sha256=sha256_file(zip_path), annotation_member=ann,
                  full_images=len(records), cell_crops=len(predictions), skipped=skipped, checkpoint_sha256=CHECKPOINTS[DEPLOYMENT_MODEL],
                  metrics=metrics_for([r['label'] for r in predictions],[r['probability'] for r in predictions]),
                  note='External annotated crop classification; species, acquisition and crop background can differ from NIH. Not a clinical validation; no model adaptation.')
    write_csv(out/'external_predictions.csv', predictions, list(predictions[0]))
    (out/'external_report.json').write_text(json.dumps(report,indent=2), encoding='utf-8')
    return report

