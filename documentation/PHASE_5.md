# Phase 5 — final evaluation and inference export

**Status:** Main notebook completed in Colab. Returned results ZIP passed CRC, locked-manifest and prediction-metric checks. The original archive is preserved at `artifacts/phase5/malaria_phase5_results.zip`; public-ready reports and graphs are in `results/phase5/`, with model binaries and Grad-CAM head weights in ignored `artifacts/phase5/deployment/`.

## Verified results

| Model | Test accuracy | Test recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Basic CNN | 97.23% | 96.92% | 97.23% | 0.9946 |
| MobileNetV3-Small | 95.88% | 96.20% | 95.90% | 0.9913 |
| EfficientNet-B0 | 95.93% | 95.67% | 95.93% | 0.9907 |

The preselected MobileNet remains the deployment candidate despite Basic CNN having the highest observed test accuracy. Its accuracy exceeds the 95% point-estimate target, with a grouped bootstrap 95% interval of 94.65%–97.20%. On 4,148 test cells, it classified 3,977 correctly (1,976 true negatives and 2,001 true positives), with 92 false positives and 79 false negatives.

| Synthetic input condition | Accuracy |
|---|---:|
| Clean | 95.88% |
| Blur | 95.61% |
| Darker | 96.00% |
| Brighter | 95.18% |
| Gaussian noise | 77.70% |
| Autoencoder-denoised | 90.57% |

Denoising recovered 12.87 percentage points under the fixed simulated Gaussian noise level, without surpassing clean classification. No threshold or model was selected from these test results.

ONNX (4,074,879 bytes) and TFLite (4,060,180 bytes) passed the 64-image validation parity checks with 100% classification agreement. ONNX is the recommended web export. The input is a float32 NHWC tensor [1,128,128,3], range [0,1], resized with aspect-preserving padding. Its output probability is [1,1], and feature map is [1,4,4,576]. The saved Grad-CAM head weights allow equivalent class-logit attribution. The reported ONNX inference median was 1.84 ms in the Colab runtime; this is not a browser or end-to-end latency benchmark. Local validation checked hashes and the Colab parity report, but did not rerun ONNX/TensorFlow inference.

Four saved sample original images match their locked manifest pixel hashes and archived predictions. Correct and misclassified cases are available for transparent demo. See [verification record](../results/phase5/verification.json).

## Run the main notebook

1. Upload `notebooks/05_Final_Evaluation.ipynb` to Google Colab. Select a T4 GPU runtime.
2. Click **Run all**. When asked, upload `artifacts/phase5/phase5_checkpoints.zip` (55,016,846 bytes). The ZIP contains all four trained checkpoints and their earlier reports. The original SHA-256 hashes, manifest and prior test-evaluation status are verified.
3. The original NIH dataset is retrieved and the exact patient-grouped manifest recreated and verified. The test set has 4,148 images (2,068 uninfected; 2,080 parasitized). No new classifier training occurs.
4. Finish the final download cell; place `malaria_phase5_results.zip` in the project root. If a later cell fails, download `/content/malaria_phase5_core_results.zip` from the Colab Files panel while the runtime is alive. The core archive is updated after each main evaluation step. Optionally set `SAVE_TO_DRIVE=True` at the start to persist the archives to Google Drive.

## Expected output

- `final_test_report.json`, `test_predictions.csv`, `test_comparison.csv`: test classification metrics at threshold 0.5, patient-group bootstrap intervals, size and latency.
- ROC curves, confusion matrices and test comparison chart.
- Grad-CAM maps, two curated labeled example cells, and available misclassified examples. The maps are coarse explanation visualizations, not segmentation ground truth.
- Six synthetic robustness conditions with actual test predictions, including autoencoder denoising.
- `deployment/export_report.json`: validation parity checks for inference-only TFLite and ONNX exports. Models qualify for deployment only when their status is `verified`. A conversion failure is recorded instead of inventing a success.

MobileNetV3-Small with clean inputs was selected on validation before opening the test partition. Neither test accuracy nor robustness results will be used to switch candidates or tune the threshold. The measured point estimate surpassed the 95% target on this locked dataset; that result does not guarantee future or external performance. The 25 MB proposal target applies to the actual verified export, not the training checkpoint; latency depends on hardware and runtime.

## Supplementary proposal experiments

`notebooks/05B_Optional_Proposal_Experiments.ipynb` is separate to avoid making the primary evaluation wait for expensive experiments. Both flags default to `False`. Set `RUN_RESNET_BASELINE=True` to train the adapted ImageNet ResNet101 baseline on the locked NIH data (up to 10 epochs). Set `RUN_EXTERNAL_TEST=True` to evaluate the frozen MobileNet on annotated test cell crops from [BBBC041](https://bbbc.broadinstitute.org/BBBC041) (approximately 2.26 GB source download). These studies have not been run or measured. Do not claim their results before actual execution. Download `malaria_phase5b_results.zip` if either is run. External raw images are not packaged in the output or committed to Git.

The reference paper is [Laghari et al. (2025)](https://doi.org/10.3390/biology14121792). Its reported 89% ResNet result is contextual, not a matched comparison: the methods describe a 15% test split but Table 4 has support of 2,756, compared with this project's independently locked 4,148 test cells. A baseline with the same locked data is more informative, but the adapted architecture and schedule do not reproduce an unavailable exact protocol. No clinical diagnostic claim is made.
