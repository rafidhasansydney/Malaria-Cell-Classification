# Supplement C - Research synthesis and paired validation analysis

**Status: complete.** Supplement A and B returned archives have been verified against the exact Phase 1 manifest and original checkpoint hashes; classification and relevant reconstruction metrics were recalculated from all 4,155 archived validation predictions. This synthesis does not train or tune models, and does not evaluate the previously opened Phase 5 test partition again.

## Research question and defensible gap

How do lightweight transfer-learning classifiers, a sparse denoising representation, and an additional spatial attention gate behave under patient-group-separated cell classification and paired synthetic corruption, with visual explanations and an inference-size-conscious deployment?

Rajaraman et al. (2018) evaluated pretrained features using patient-level cross-validation on the NIH malaria dataset and documented a substantial difference between cell-level (98.6%) and patient-level (95.9%) accuracy. Their discussion connects patient-level performance to staining variation. Therefore, patient-level leakage mitigation is established practice, not a novelty of our project. Laghari et al. (2025), the proposal's reference paper, compared multiple transfer-learning CNNs and discussed image quality, staining, data coverage, lightweight deployment and external validation as unresolved limitations. Its reported 89% ResNet results involve a different reported evaluation setup; they cannot establish our superiority under a matched protocol. This rationale supports studying *the joint trade-offs among model compactness, synthetic-noise robustness, sparse representation, and explainability under an explicitly locked group split*. It does not establish that no prior malaria paper has examined any combination of these techniques. A broader systematic search and external testing would be needed for a stronger novelty or generalizability claim.

### Focused related work for manuscript

1. S. Rajaraman et al., “Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear images,” PeerJ, vol. 6, e4568, 2018. DOI: https://doi.org/10.7717/peerj.4568. Patient-level validation and staining-related generalization (Table 6).
2. A. A. Laghari et al., “Malaria Parasite Cell Classification Using Transfer Learning with State-of-the-Art CNN Architectures,” Biology, vol. 14, no. 12, 1792, 2025. DOI: https://doi.org/10.3390/biology14121792. Transfer learning, contextual results and limitations (Sec. 5.10, Table 4).
3. P. Vincent, H. Larochelle, Y. Bengio and P.-A. Manzagol, “Extracting and Composing Robust Features with Denoising Autoencoders,” ICML, pp. 1096–1103, 2008. DOI: https://doi.org/10.1145/1390156.1390294. Denoising objective; reconstruct clean inputs from corrupted inputs.
4. I. Goodfellow, Y. Bengio and A. Courville, Deep Learning, MIT Press, 2016, Ch. 14. https://www.deeplearningbook.org/contents/autoencoders.html. Undercomplete bottlenecks and sparse activity penalties.
5. A. Howard et al., “Searching for MobileNetV3,” ICCV, 2019. https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html. Efficient mobile backbone and native lightweight channel attention.
6. M. Tan and Q. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” ICML, PMLR 97, pp. 6105–6114, 2019. https://proceedings.mlr.press/v97/tan19a.html. Compound network scaling and transfer-learning comparison architecture.
7. S. Woo, J. Park, J.-Y. Lee and I. S. Kweon, “CBAM: Convolutional Block Attention Module,” ECCV, 2018. https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.php. Channel-average and maximum spatial descriptors inspired our identity-initialized 3x3 spatial gate; our experiment is not a full CBAM reproduction.
8. R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” ICCV, 2017. https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html. Gradient-based coarse class attribution; explanation maps are not annotated parasite masks.

## Final supplementary comparisons (validation only)

| Variant | Accuracy | Recall | F1 | AUC (Keras) |
|---|---:|---:|---:|---:|
| Clean/original classifier | 95.76% | 95.05% | 95.78% | 0.9919 |
| Synthetic noisy | 84.72% | 76.90% | 83.57% | 0.9262 |
| Ordinary denoised | 93.62% | 90.29% | 93.47% | 0.9815 |
| Sparse denoised | 93.72% | 91.00% | 93.61% | 0.9833 |
| Matched control head | 95.64% | 94.29% | 95.63% | 0.9916 |
| Added spatial attention | 95.64% | 94.33% | 95.63% | 0.9916 |

Reconstruction: ordinary AE MSE 0.000849909 vs sparse AE MSE 0.000669742; PSNR 30.80 vs 31.96 dB; SSIM 0.9438 vs 0.9578; near-zero activation 8.95% vs 64.26% at abs(z) < 0.001. Both share a 16x16x32 latent tensor (8,192 elements; 83.33% fewer than 49,152 input elements); do not equate this to a file compression ratio. Additional spatial attention adds 19 learned parameters to the matched head. It does not improve accuracy in this run; the original clean classifier remained slightly better.

### Paired group-bootstrap analysis

`python -m src.research_analysis` matches both experiments to the same 4,155 validation cells and resamples the 30 conservative patient groups 4,000 times with seed 42, preserving pairing and computing cell-weighted differences. Results are exploratory percentile intervals, not multiple-comparison-adjusted statistical tests or independent test results.

| Paired change | Point estimate | 95% interval |
|---|---:|---:|
| Sparse denoised vs noise, accuracy | +9.001 pp | +5.825 to +11.275 pp |
| Sparse denoised vs ordinary, accuracy | +0.096 pp | -0.410 to +0.437 pp |
| Sparse denoised vs ordinary, recall | +0.714 pp | -0.181 to +1.940 pp |
| Sparse vs ordinary, mean PSNR | +1.158 dB | +0.971 to +1.354 dB |
| Sparse vs ordinary, near-zero fraction | +55.312 pp | +54.977 to +55.741 pp |
| Attention vs matched control, accuracy | 0.000 pp | -0.079 to +0.073 pp |
| Attention vs matched control, recall | +0.048 pp | 0.000 to +0.241 pp |

Interpretation: reconstruction and sparsity improvements are evident in this paired validation sample; the small classification lift over ordinary denoising cannot be claimed as a reliable improvement. Added spatial attention provides no accuracy advantage over the matched control. These negative or modest findings are part of the research, not failures to conceal. Preserve the preselected deployment model. A future independent external dataset, multiple seeds, different real-world corruptions and high-resolution attention are potential extensions, not completed work.

## Instructor requirement coverage

| Requirement | Actual implementation / documented evidence |
|---|---|
| Basic CNN, training, validation and testing | Phases 1, 2, 5; fixed threshold, held-out results |
| Callbacks | EarlyStopping, ModelCheckpoint, LR scheduling/reduction |
| Preprocessing, resizing, normalization, augmentation | 128x128 aspect-preserving pad; [0,1]; training-only flips, rotations, brightness |
| Image segmentation | Phase 4 heuristic foreground mask; no expert masks |
| Transfer learning and fine-tuning | Phase 3 pretrained MobileNetV3-Small and EfficientNet-B0; head then top 30% |
| Autoencoder and decoder | Phase 4 convolutional denoising; Supplement A sparse objective |
| Sparse encoding and denoising | Supplement A actual L1-penalized latent reconstruction and comparison |
| Dimensionality reduction | 49,152 input to 8,192 latent elements; measured sparsity |
| Explainable AI | Phase 5 class-specific Grad-CAM; Supplement B Grad-CAM vs spatial gain |
| Attention mechanism | Native SE in MobileNetV3; controlled added spatial gate in Supplement B |
| Data leakage | Locked group split and exact pixel duplicate/hash checks; no shared verified groups |
| Research gap | Focused literature context above; avoid unsupported novelty claim |

Paper-ready artifacts: `results/research/sparse_denoising/`, `results/research/spatial_attention/`, `results/research/summary/` and original Phase 1–5 reports. The manuscript should separate original held-out test results from later exploratory validation-only experiments. No further Colab training is required to cover the current technical requirements. A teacher-mandated external dataset, wider literature search, or other experiment would be additional work.
