# Phase 3 — Transfer learning and fine-tuning

## Run the notebook

1. Upload `notebooks/03_Transfer_Learning.ipynb` to Google Colab.
2. Select a GPU runtime (T4 if available) and run all cells. No manual dataset upload is needed; the notebook checks the same source and manifest SHA-256 hashes used in Phase 2.
3. The default configuration trains MobileNetV3-Small and EfficientNet-B0, 4 frozen-backbone epochs plus 8 fine-tuning epochs maximum per model, with batch size 32. Training time depends on the GPU and model; allow enough time for both runs. If quota or time is limited, set `MODEL_KEYS` to one model and run the other separately, keeping both result archives. For persistent stage checkpoints, enable `SAVE_TO_DRIVE` and authorize Google Drive.
4. Each completed model is copied to an export directory, and the final cell creates `malaria_phase3_results.zip`. Keep the downloaded ZIP in the project root for verification. If a second model takes too long, the first model folder can already be downloaded from the runtime's Files pane, or turn on `DOWNLOAD_AFTER_EACH_MODEL` in the configuration before starting.

## Training protocol

Both Keras Applications initialize with ImageNet weights (not malaria-specific pretrained weights). Use the same locked patient-grouped train and validation splits, same 128×128 aspect-preserving preprocessing and normalized [0,1] public input as the Basic CNN. The model rescales to [0,255] internally before the backbone's included preprocessing. Training-only flips, rotations and brightness augmentation are applied before this transformation. Test images are excluded from model training, validation and selection.

### Stage 1 — Feature extraction

Freeze the complete pretrained backbone. Train a new binary classifier head with global average pooling, a dense layer, dropout and sigmoid. Adam learning rate: 0.001. Select the lowest validation-loss checkpoint.

### Stage 2 — Partial fine-tuning

Reload the best Stage 1 checkpoint. Enable the last 30% of backbone layers, keeping all BatchNormalization layers frozen and running the backbone in inference mode. Recompile with a lower learning rate (0.0001). Use validation-based early stopping, adaptive learning rate reduction, checkpointing, CSV logging and numerical failure detection. Select the better of the two stage checkpoints by validation loss; fine-tuning is not assumed to help.

## Comparison

Compare each selected transfer-learning model with the actual Phase 2 Basic CNN: accuracy, precision, recall, specificity, F1, ROC-AUC, validation loss, model parameters, checkpoint file size and training time. Use identical validation images and threshold 0.5. Model selection and comparisons are based on validation only; the final test outcome is reserved for Phase 5. Model size here is a serialized Keras checkpoint including training state, not the eventual inference export size.

The target 95% accuracy is not a guaranteed outcome. A model that improves accuracy but reduces recall or increases size has a trade-off; the real comparison will determine the appropriate candidate.

The new models include a named `gradcam_features` layer for later explainability.

## Completed experiments (21 December 2026)

Both models trained for 4 frozen-backbone and 8 fine-tuning epochs on the locked patient-grouped data. Both selected fine-tuning epoch 7 (global epoch 11), based on the minimum validation loss. The actual validation comparison is:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Training time | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basic CNN | 95.28% | 97.04% | 93.52% | 95.25% | 0.9880 | 30m 40s | 444,257 |
| MobileNetV3-Small | 95.76% | 96.52% | 95.05% | 95.78% | 0.9919 | 10m 7s | 1,013,105 |
| EfficientNet-B0 | 95.31% | 96.40% | 94.24% | 95.30% | 0.9890 | 12m 27s | 4,213,668 |

MobileNetV3-Small improved validation accuracy by 0.48 percentage points and recall by 1.52 percentage points relative to Basic CNN. False negatives fell from 136 to 104, at the cost of an increase in false positives from 60 to 72. EfficientNet-B0 offered a smaller accuracy gain and had a substantially larger serialized checkpoint (43.49 MB vs. MobileNetV3-Small's 11.08 MB; Basic CNN is 5.45 MB). These are checkpoint sizes including training state; inference export sizes remain to be measured.

All 4,155 validation prediction paths and labels for both models matched the locked manifest. All reported confusion counts and threshold-based metrics were independently recomputed, both checkpoint hashes and their inner Keras ZIP integrity verified, and the embedded baseline report matched Phase 2. Fresh TensorFlow inference was not run locally. The final test set has not been evaluated. MobileNetV3-Small is the leading validation candidate, not a proven final-test winner.

The complete archive is retained at `artifacts/phase3/malaria_phase3_results.zip`; the comparison and actual experiment evidence are in `results/phase3/`.
