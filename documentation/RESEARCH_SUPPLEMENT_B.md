# Supplement B - Spatial attention ablation

**Status: completed in Colab; archive, both checkpoint hashes, locked validation rows, metrics and best epochs verified locally.**

1. Open `notebooks/06B_Spatial_Attention.ipynb` in Google Colab. Select T4 GPU, optionally set `SAVE_TO_DRIVE = True` in Step 1, then Run all.
2. Step 3 requests the SAME `artifacts/research/sparse_denoising_checkpoints.zip` (10.3 MB) used in Supplement A. It verifies/extracts the original MobileNetV3 checkpoint only, not the sparse result archive.
3. Step 4 recreates the locked NIH manifest. Step 5 caches 4x4x576 train (19,255) and validation (4,155) feature maps in RAM. This is the main GPU workload; the backbone remains frozen. Step 6 trains matched heads for at most 5 epochs each with fixed seed, Adam 0.0001, batch 128, callbacks and validation loss checkpointing.
4. Step 7 generates actual validation predictions, classification metrics, plots and paired Grad-CAM/spatial-gain illustrations. Step 8 downloads `malaria_attention_results.zip`; place it in the project root. If download fails, use the Files pane or the optional Drive copy in `MyDrive/MalariaResearch/SpatialAttention/`.

The control and added-spatial-attention heads share the previously trained backbone (including native SE). Both initialize from the original classifier weights, and the added channel-mean/max-based 3x3 spatial gate begins at identity (`2 * sigmoid(0) = 1`). The gate adds 19 trainable parameters. Initial predictions must match the original checkpoint within 0.0001. Cached clean features avoid costly repeated CNN passes and fresh augmentation for both arms. The original trained classifier is also included as a frozen reference. No test set is evaluated or used for new model selection; the original deployment stays locked. Grad-CAM and attention gain are different quantities. Coarse 4x4 feature maps are not expert segmentation labels. Single exploratory validation comparisons are not proof of statistical significance or clinical performance.

## Verified outcomes

| Model | Validation accuracy | Recall | F1 | ROC-AUC (Keras) |
|---|---:|---:|---:|---:|
| Original MobileNetV3-Small | 95.76% | 95.05% | 95.78% | 0.9919 |
| Matched control head | 95.64% | 94.29% | 95.63% | 0.9916 |
| Added spatial attention head | 95.64% | 94.33% | 95.63% | 0.9916 |

Both heads stopped after three epochs and selected epoch 1 by validation loss. Initial probability parity error was 1.19e-7 for both; 19 additional trainable parameters in the spatial gate. Feature extraction took 153.4 s; control and attention head training took 9.8 and 11.9 s. Spatial attention correctly classified one additional infected cell and one fewer uninfected cell than the matched control, so accuracy was unchanged. Original classifier remains the deployment candidate. Results and figures: `results/research/spatial_attention/`. Original returned archive: `artifacts/research/malaria_attention_results.zip`. No clean test comparison has been repeated for the new heads.
