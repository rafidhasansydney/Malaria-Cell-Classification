# Phase 4 — Image segmentation and convolutional autoencoder

## Run instructions

1. Upload `notebooks/04_Segmentation_Autoencoder.ipynb` to Colab and select T4 GPU (or another available GPU).
2. Click **Run all**. When the checkpoint upload prompt appears, choose `artifacts/phase3/mobile_net_v3_small_checkpoint.keras`. This is the exact best Phase 3 model, verified by SHA-256 and extracted from the preserved results ZIP. If the current Colab runtime already has that checkpoint, no upload is needed. The dataset and locked manifest are reconstructed and verified automatically.
3. The default autoencoder run is a maximum of six epochs; early stopping may end it sooner. The encoder and decoder are trained together, and the best validation reconstruction-loss checkpoint is saved. If GPU memory is constrained, use batch size 16. Set `SAVE_TO_DRIVE = True` before running if you need persistent checkpoints.
4. A separate cell evaluates the frozen MobileNetV3-Small on every validation image in four forms: clean, foreground segmented, synthetically noisy, and autoencoder reconstructed from the noisy image. This does not train the classifier again. The noisy and reconstructed variants use the same per-batch stateless noise. Results may be worse than the original input; we record the real outcome.
5. Download `malaria_phase4_results.zip` and put it in the project root. This includes the trained autoencoder, reconstruction and segmentation figures, ablation predictions, metrics and report.

## Image segmentation

NIH classification data already consists of cropped cell images; it does not provide expert pixel masks for this experiment. Our segmentation is a foreground estimation, not a parasite segmentation or clinically validated mask. Convert the maximum RGB channel to 8-bit intensities, threshold above 12, apply 3×3 morphological closing, select the largest external contour and fill its interior. The mask is applied to the original RGB image. If the estimated foreground occupies less than 5% of the image, retain the input unchanged and mark a fallback. Report mean/median foreground coverage and fallback count; no Dice or IoU against nonexistent expert annotations.

## Encoding and decoding

Three stride-2 convolutional layers encode 128×128×3 RGB into a 16×16×32 spatial latent representation. Three transposed-convolution layers upsample it, followed by a sigmoid RGB reconstruction. This reduces the number of tensor elements by 6×, not necessarily the serialized image byte size. Training inputs are clipped Gaussian-corrupted images (noise standard deviation 0.10 in normalized coordinates), while the reconstruction targets are clean originals from the training partition. Validation uses a reproducible synthetic noise realization, not genuine microscopy degradation. No final test images are used.

The report includes MSE, MAE, PSNR, SSIM and heuristic foreground-only MSE, measured between clean reference and both noisy input and reconstructed output. These metrics quantify reconstruction, not parasite visibility or diagnostic quality. Separately compare classification performance using the same frozen MobileNetV3-Small at threshold 0.5 so a visually pleasing reconstruction is not automatically considered better.

## Validation ablation

| Input variant | Purpose |
|---|---|
| Clean | Reproduce Phase 3 model performance |
| Segmented | Test foreground masking on original images |
| Noisy | Measure synthetic corruption impact |
| Reconstructed | Measure classifier response after denoising the exact same corruption |

The notebook checks whether clean confusion counts match the earlier Phase 3 result and flags any mismatch. All predictions use the 4,155-image validation partition; the held-out 4,148-image test set remains untouched. Inspect any accuracy/recall/F1 trade-offs before choosing the final classification input. A weaker preprocessing variant remains a valid experiment and should be reported honestly.

## Completed experiment (21 December 2026)

The actual autoencoder completed all six epochs in 417.18 seconds (6 min 57 s); the best validation reconstruction-loss checkpoint was epoch 5. It has 37,891 parameters, a 16×16×32 latent representation, and a 516,015-byte serialized checkpoint.

| Frozen classifier input | Validation accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Clean | 95.76% | 95.05% | 95.78% | 0.9919 |
| Segmented | 95.72% | 94.95% | 95.73% | 0.9919 |
| Synthetic noise | 84.72% | 76.90% | 83.57% | 0.9262 |
| Reconstructed | 93.62% | 90.29% | 93.47% | 0.9815 |

The segmented variant was slightly worse than the clean input: 2 more false negatives, with the same false-positive count. Foreground segmentation had 65.20% mean mask coverage and zero fallback cases; there are no expert mask annotations to measure segmentation accuracy.

| Paired reconstruction metric | Noisy input | Reconstructed output |
|---|---:|---:|
| MSE | 0.008151 | 0.000850 |
| MAE | 0.065542 | 0.013828 |
| PSNR | 20.89 dB | 30.80 dB |
| SSIM | 0.2132 | 0.9438 |
| Heuristic foreground MSE | 0.009831 | 0.001285 |

The autoencoder recovered 8.90 percentage points of validation classification accuracy under the specified synthetic noise, reducing false negatives from 485 to 204. It did not recover clean-image performance, so clean inputs remain the primary final comparison protocol. This experiment does not establish robustness on real clinical degradation.

ZIP integrity, inner Keras checkpoint integrity and hashes, all 4,155 validation paths/labels, reported four confusion matrices and threshold metrics, and mean per-image MSE were verified from the exported files. The clean confusion matrix exactly matches Phase 3. Fresh TensorFlow inference was not performed locally. The test set is still unevaluated.

The complete archive is retained at `artifacts/phase4/malaria_phase4_results.zip`; the actual report, figures and prediction evidence are in `results/phase4/`.
