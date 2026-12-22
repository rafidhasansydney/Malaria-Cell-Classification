# Supplement A — Sparse denoising autoencoder

**Status: completed in Colab; archive, checkpoint hash, locked validation rows and metrics verified locally.** Original Phase 1–6 files, metrics and deployment candidate remain unchanged.

## Colab instructions

1. Upload `notebooks/06A_Sparse_Denoising_Autoencoder.ipynb` to Colab. Select a T4 GPU runtime.
2. If desired, set `SAVE_TO_DRIVE = True` in **Step 1** and authorize Drive. This preserves both the run directory and result ZIPs across disconnections.
3. Click **Run all**. **Step 3** prompts for `artifacts/research/sparse_denoising_checkpoints.zip` (10.3 MB). Choose that ZIP, not the older Phase 4/5 results ZIP. Its two model binaries and reports are verified against the original checkpoint and manifest hashes.
4. **Step 4** prepares the exact locked NIH dataset. **Step 5** trains the new model for up to six epochs; wait for the epoch logs. **Step 6** compares the frozen classifier on all 4,155 validation images, using the same noise for both autoencoders. Steps 7–8 display and download results.
5. Place `malaria_sparse_denoising_results.zip` in the project root. If the final browser download fails, use the Colab Files panel to download `/content/malaria_sparse_denoising_results.zip`. A training-only recovery ZIP is `/content/malaria_sparse_training_partial.zip`; it is not the completed result. With Drive enabled the run and timestamped ZIP copies are in `MyDrive/MalariaResearch/SparseDenoising/`.

## Experimental method

- Same 128×128 RGB input, 16×16×32 undercomplete bottleneck, decoder and 37,891 learned parameters as Phase 4. The input has 49,152 elements and latent code 8,192 elements (6:1 tensor-element ratio). This is not a measured file compression ratio.
- Train from scratch on the original 19,255 training images with clipped Gaussian noise (standard deviation 0.10) and clean reconstruction targets. Add `0.002 × mean(abs(latent))` to the reconstruction MSE. The coefficient is prespecified, not tuned against test results. Reusing Phase 4's ordinary checkpoint avoids rerunning the original model training.
- Batch size 32, Adam 0.001, maximum 6 epochs. Choose the checkpoint by unpenalized validation reconstruction MSE, using ModelCheckpoint, EarlyStopping and ReduceLROnPlateau.
- Freeze the original MobileNetV3-Small classifier, ordinary autoencoder and sparse autoencoder. Evaluate paired inputs on the same locked 4,155 validation images: clean, noisy, ordinary reconstruction and sparse reconstruction. Report fixed-threshold classification metrics and ROC-AUC, MSE/MAE/PSNR/SSIM, heuristic foreground MSE, mean absolute latent activation, exact-zero fraction and near-zero fraction (`abs(z) < 0.001`).
- Checkpoint hashes and exact manifest enforce reproducibility. Phase 5 already evaluated the test partition; this additional exploratory experiment does not use it. No independent-test result or clinical claim is made. A sparsity increase may come at the cost of reconstruction or infected-cell recall; do not assume improvement.

## Expected outputs

- `best_sparse_autoencoder.keras`, `sparse_training_report.json`, `sparse_model_summary.txt`, training history and curves.
- `sparse_denoising_report.json`, `sparse_validation_predictions.csv`, classification/reconstruction/latent comparison CSVs.
- Classification, reconstruction and latent-activation charts; original/noisy/denoised and latent example images.

Next: verify the actual supplementary result ZIP, then implement a controlled spatial-attention comparison (Supplement B). Keep the original production inference model unchanged. Write the research paper after collecting actual supplementary results and reviewing prior work.

## Verified results

| Condition | Accuracy | Recall | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|
| Clean | 95.76% | 95.05% | — | — |
| Noisy | 84.72% | 76.90% | 20.89 | 0.2132 |
| Ordinary denoised | 93.62% | 90.29% | 30.80 | 0.9438 |
| Sparse denoised | 93.72% | 91.00% | 31.96 | 0.9578 |

Sparse latent near-zero fraction: 64.26%, compared with 8.95% in the ordinary AE. Reconstruction MSE decreased from 0.000849909 to 0.000669742 (~21.2% relative). Accuracy improved by 0.096 percentage points relative to ordinary AE, not evidence of a statistically significant difference. Six epochs took 410 seconds. Original clean classification and deployment remain unchanged. Full verified reports and graphs: `results/research/sparse_denoising/`. Original returned archive: `artifacts/research/malaria_sparse_denoising_results.zip`.
