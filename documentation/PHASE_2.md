# Phase 2 — Basic CNN training in Google Colab

## Run instructions

1. Open Colab and upload `notebooks/02_Basic_CNN_Training.ipynb` from this project's `notebooks` folder.
2. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU). No GPU is guaranteed on the free tier.
3. Click **Run all**. The notebook writes its own source modules into the runtime. It will reuse Phase 1 images if they are available in the same runtime; otherwise it downloads the original NIH files again. It checks their recorded SHA-256 hashes, recreates the patient-grouped manifest, and requires an exact match to the verified Phase 1 manifest hash before starting training. You do not need to upload a dataset or ZIP.
4. The default is 25 maximum epochs with batch size 32, Adam, and adaptive learning rate reduction. Early stopping may end the run sooner. For a resource-constrained exploratory run, change the notebook settings; record the changes. If GPU memory is insufficient, try batch size 16.
5. Wait until the validation metrics, training curves and confusion matrix are displayed. Download `malaria_phase2_results.zip` using the final cell. It contains the best trained `.keras` checkpoint, real training history and validation results. Place the downloaded ZIP in the project root for verification. Keep it safe; no need to upload trained checkpoints to GitHub yet.

By default the run directory is Colab-local. For persistent checkpoints if the session disconnects, set `SAVE_TO_DRIVE = True` in the configuration cell and authorize the Drive mount. Each run has a new timestamped directory. A failed run is not a valid completed experiment; the saved best checkpoint, if available, may be inspected, but do not represent it as a complete result.

## Locked split

| Partition | Uninfected | Parasitized | Total |
|---|---:|---:|---:|
| Train | 9,656 | 9,599 | 19,255 |
| Validation | 2,055 | 2,100 | 4,155 |
| Test (reserved) | 2,068 | 2,080 | 4,148 |

The test partition is excluded from the training and validation input pipelines. Final test metrics are deliberately reserved for Phase 5, after the candidate models have been chosen on validation data. No achieved accuracy is stated before training.

## CNN design

Inputs are aspect-preserving, padded 128×128 RGB values in [0,1]. TensorFlow's bilinear resize and antialiasing are used consistently for the training and inference pipeline; the earlier Pillow preview can differ in interpolation details. The CNN learns filters from scratch. Three convolution blocks use two 3×3 convolutions, batch normalization, ReLU, and max pooling at 32, 64 and 128 channels. A final convolution, global average pooling, dense layer, dropout and sigmoid produce one probability of the parasitized class. Augmentation runs inside the model only during training; validation uses no random transforms.

### Training callbacks

- `ModelCheckpoint`: saves the best full model according to validation loss.
- `EarlyStopping`: stops after five validation-loss epochs without improvement and restores the best weights.
- `ReduceLROnPlateau`: adaptive learning rate scheduling, reducing on validation-loss stagnation after two epochs.
- `LearningRateScheduler`: alternative explicit five-epoch step schedule via `LR_SCHEDULE = "step"`. Only one learning rate controller is active per run.
- `CSVLogger`: records per-epoch metrics; `TerminateOnNaN`: ends invalid numerical training.

The best checkpoint is reloaded and evaluated on validation data. Reported metrics include loss, accuracy, ROC AUC, precision, recall, F1, specificity, and a confusion matrix at threshold 0.5. These are validation results, not final test accuracy.

## Deliverables

`best_cnn.keras`, `model_summary.txt`, `training_history.csv`, `training_report.json`, `validation_predictions.csv`, `training_curves.png`, `validation_confusion_matrix.png`.

## Completed experiment (21 December 2026)

The actual Colab GPU experiment completed all 25 requested epochs in 1,840.16 seconds. The best checkpoint was selected at epoch 24 by minimum validation loss (0.13286). It has 444,257 parameters and a 5,454,276-byte serialized Keras checkpoint.

| Metric (validation only) | Result |
|---|---:|
| Accuracy | 95.28% |
| Precision | 97.04% |
| Recall | 93.52% |
| Specificity | 97.08% |
| F1 | 95.25% |
| ROC-AUC | 0.9880 |

Confusion matrix at threshold 0.5: TN=1,995, FP=60, FN=136, TP=1,964. There were 3,959 correct predictions out of 4,155 validation images. ZIP integrity, checkpoint SHA-256, exact Phase 1 manifest hash, all validation prediction paths and labels, and the reported confusion counts were verified locally. The checkpoint archive structure was inspected, but fresh TensorFlow inference was not run on the local machine. The report confirms the 4,148-image test set has not been evaluated.

The full downloaded archive, including the trained model, is preserved at `artifacts/phase2/malaria_phase2_results.zip`. Actual reports, plots, history and predictions are under `results/phase2/`. Phase 3 should use the identical locked split for fair transfer-learning comparison.
