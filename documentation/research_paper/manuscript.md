# Patient-Grouped Evaluation of Compact CNNs, Sparse Denoising and Spatial Attention for Malaria Cell Classification
Rafid Hasan Sydney, Dhiraj Dhar Dip, and Rubaath Ferdous
B.Sc. in Software Engineering, Metropolitan University, Sylhet, Bangladesh

## Abstract
Microscopic malaria cell classification requires models that generalize across patients and remain usable when image quality changes. This study compares a basic convolutional neural network (CNN), MobileNetV3-Small and EfficientNet-B0 on 27,558 labeled red blood cell images from the NIH malaria dataset. We used a fixed patient-grouped split, checked for duplicate images and kept the test partition separate from model development. MobileNetV3-Small was selected on validation data and achieved 95.88% accuracy, 96.20% recall and 0.9913 area under the receiver operating characteristic curve on 4,148 test cells. The basic CNN achieved 97.23% test accuracy. Gaussian noise reduced MobileNetV3-Small test accuracy to 77.70%; a conventional denoising autoencoder recovered it to 90.57%. In subsequent validation experiments, an L1-regularized sparse autoencoder reduced reconstruction mean squared error by 21.2% relative to the ordinary autoencoder and increased near-zero latent activations from 8.95% to 64.26%. Added spatial attention and a matched control attained identical validation accuracy (95.64%). Grad-CAM visualizations and a verified 4.07 MB ONNX export support browser-based demonstration. These results show the value of measuring robustness, compression and model explanations alongside classification accuracy, while limiting conclusions to the evaluated dataset.

**Index Terms:** Malaria cell classification, convolutional neural network, transfer learning, sparse denoising autoencoder, spatial attention, data leakage, Grad-CAM.

## I. INTRODUCTION

Microscopy remains an important method for examining malaria parasites in stained blood smears. Reviewing images of individual red blood cells is a visual task in which staining, cell appearance and small parasite structures can affect recognition. A computer vision model may assist image review, but performance on isolated cell crops alone does not establish that it can diagnose malaria in a patient [1].

CNNs have been studied as a means of distinguishing parasitized and uninfected cells. Laghari et al. [2] compared eight pretrained architectures on the public malaria dataset and reported 89% accuracy for ResNet-50 and ResNet-101. They also discussed limitations involving computational requirements, image variability and external validation. This motivated a study of compact models and image quality rather than another architecture comparison based solely on clean-image accuracy.

In this work, we compare a CNN trained from scratch with two compact transfer-learning architectures using the same group partition. We then examine whether restoring corrupted cell images with convolutional autoencoders improves predictions, and whether sparsity regularization contributes to reconstruction quality and downstream accuracy. A separate experiment isolates the effect of an additional spatial attention gate. Finally, Grad-CAM and an inference model export are used to inspect predictions and demonstrate the selected model in a browser. The primary endpoint is cell-level classification on the locked NIH test partition; subsequent ablations use validation data only.

## II. RELATED WORK AND RESEARCH GAP

Rajaraman et al. [1] examined pretrained CNN features for malaria classification and evaluated performance through patient-level cross-validation. Their reported accuracy differed between cell-level and patient-level evaluation (98.6% and 95.9%, respectively). This is a useful indication that treating highly related cell images as independent examples can lead to optimistic estimates. Laghari et al. [2] also described patient grouping and a stratified split. Their Table 4 reports a test support of 2,756 cells, whereas the methods describe a 15% test allocation. As our locked test partition contains 4,148 cells and the exact earlier partition is unavailable, the published 89% is contextual evidence rather than a directly reproduced baseline.

Compact and interpretable malaria classifiers are not new. Fuhad et al. [3] investigated CNN-based detection and smartphone use. Islam et al. [4] combined transformer attention with Grad-CAM explanations. Pattanaik et al. [5] explored stacked denoising autoencoders as feature extractors for blood smear cell classification. Liang and Sun [6] demonstrated that CNN-based malaria classification can be sensitive to adversarial perturbations and studied a lightweight robust model. These studies motivate careful evaluation of attention, denoising and deployment requirements; they also mean that none of these ideas can be claimed as a first use in malaria research.

Our specific research question is whether a compact classifier can retain useful performance on patient-separated cells, how much a sparse denoising representation changes reconstruction and classification after a fixed synthetic corruption, and whether adding a spatial gate to an already trained backbone changes outcomes. This is a controlled comparative study rather than a claim of a new diagnostic architecture. We report clean test results, paired validation ablations, size and uncertainty separately to make these trade-offs visible.

## III. MATERIALS AND METHODS

### A. Dataset and leakage control

The study uses the NIH/NLM thin blood smear cell image collection [7], which contains 13,779 parasitized and 13,779 uninfected cells. The original archive and the two patient mapping files were downloaded from the official distribution. Each RGB image was decoded, identified by its source path, associated with its patient identifier and hashed using its exact pixel values. Our audit retained 27,558 unique images; no exact duplicates were excluded.

Patient identifiers and the leading C-number in image filenames were linked conservatively to form 200 groups. A seeded group assignment (seed 42) searched 2,500 candidate partitions for class counts close to the desired 70:15:15 allocation. Entire groups, not individual images, were assigned to a single partition. No patient ID, linked group, C-number, image path or exact pixel hash appeared across splits. This check does not exclude every possible near-duplicate or unrecorded relationship. Table I presents the final partition; the same manifest was used in every experiment.

TABLE I. LOCKED PATIENT-GROUPED DATASET PARTITION
| Split | Uninfected | Parasitized | Total | Groups |
|---|---:|---:|---:|---:|
| Training | 9,656 | 9,599 | 19,255 | 140 |
| Validation | 2,055 | 2,100 | 4,155 | 30 |
| Test | 2,068 | 2,080 | 4,148 | 30 |
| Total | 13,779 | 13,779 | 27,558 | 200 |

FIGURE workflow. Overview of the locked split, classifier development and separate validation ablations. No later experiment uses test outcomes for tuning.

### B. Preprocessing and augmentation

Images were converted to RGB and resized to 128 × 128 pixels with aspect ratio preserved by padding. Pixel intensities were converted to floating-point values in [0, 1]. The class mapping was fixed as uninfected = 0 and parasitized = 1. Classifier training used horizontal and vertical flips, random rotation up to 12 degrees in either direction, and brightness variation of up to 0.08 on the normalized scale. Augmentation was applied only to the training input through Keras layers. Validation and ordinary test images were not randomly augmented. Synthetic corruption was introduced separately for the robustness experiments.

### C. Classification models and training

The baseline CNN has three convolutional blocks with 32, 64 and 128 filters. Each block contains two 3 × 3 convolutions, batch normalization and ReLU activation, followed by 2 × 2 max pooling. A final 128-filter convolution and global average pooling feed a 64-unit dense layer, dropout (0.30) and a sigmoid classifier. The network contains 444,257 parameters.

MobileNetV3-Small [8] and EfficientNet-B0 [9] were initialized with ImageNet weights and used without their original classification heads. Global average pooling, a 128-unit ReLU dense layer, dropout (0.30) and a sigmoid output were appended. The input was rescaled to the range required by each backbone. MobileNetV3 uses squeeze-and-excitation within its architecture, providing native channel attention. We did not remove this attention in subsequent experiments.

All classifiers used binary cross-entropy and Adam, with a batch size of 32. The basic CNN trained for 25 epochs at an initial learning rate of 0.001. The transfer-learning models first trained the classification head for four epochs with the backbone frozen, then enabled the final 30% of backbone layers for up to eight epochs at a reduced learning rate of 0.0001. Batch normalization layers were frozen during fine-tuning. Checkpoints were selected by minimum validation loss. EarlyStopping, ModelCheckpoint and ReduceLROnPlateau controlled training; the classification threshold was fixed at 0.5. Experiments were conducted using TensorFlow 2.22.0 in a Google Colab GPU runtime, with seed 42.

### D. Foreground segmentation and denoising

The dataset contains cropped single cells rather than full blood smear fields, and expert parasite masks are not available. We estimated the cell foreground by thresholding the maximum RGB channel, using morphological closing with a 3 × 3 kernel and filling the largest external contour. The original image was retained if the mask covered less than 5% of the input. This is an image preprocessing experiment, not supervised parasite segmentation. Its effect was measured on the frozen classifier.

Denoising autoencoders were introduced to learn a reconstruction of a clean image from a corrupted version [10]. Our convolutional autoencoder takes pixels in [0, 1] and adds clipped Gaussian noise with standard deviation 0.10 before encoding. Three stride-two convolutional layers (16, 32 and 32 filters) produce a 16 × 16 × 32 latent tensor. Three transposed convolutional layers (32, 32 and 16 filters) and a final three-channel sigmoid convolution restore the 128 × 128 × 3 image. The input contains 49,152 scalar elements, and the latent tensor contains 8,192, a sixfold reduction in element count (83.33%). This describes dimensionality reduction, not a measured compression ratio in file bytes. The architecture has 37,891 trainable model parameters.

FIGURE autoencoder. Convolutional encoder and decoder. The sparse variant adds a penalty on the latent tensor while keeping the same architecture and parameter count.

The ordinary autoencoder minimizes mean squared reconstruction error. To obtain a sparse representation, we introduced an L1 activity penalty on the latent tensor, following the distinction between an undercomplete representation and explicit sparsity regularization [11]. For a clean target x, latent encoder output z and reconstruction x_rec from the corrupted input, the sparse objective is

EQUATION L = mean[(x - x_rec)²] + λ mean(|z|),    λ = 0.002. (1)

Unlike an L1 penalty on the weights, this term directly penalizes latent activation magnitude. Both models were trained with Adam (0.001) on the training images, using batch size 32 and a maximum of six epochs. The sparse checkpoint was selected by unpenalized validation reconstruction MSE, preserving a comparable selection criterion. The ordinary Phase 4 checkpoint was reused in the later sparse comparison rather than retrained in the same runtime. Validation noise was fixed per batch (seed 142) so that the original, noisy and reconstructed inputs could be compared in pairs. The frozen classifier was not retrained on denoised examples.

### E. Spatial attention experiment

To evaluate additional attention without confounding the comparison with a newly trained backbone, we extracted the 4 × 4 × 576 feature maps from the selected MobileNetV3-Small. The two classification heads shared the same frozen backbone, the original head weights, the same feature arrays and training budget. The matched control consists of global average pooling, a 128-unit dense layer, dropout and a classification output.

The additional spatial gate was inspired by the channel average and channel maximum descriptors used in CBAM [12], but is not a reproduction of the complete CBAM architecture. For a feature tensor F, we concatenate the channel-wise mean and maximum into two spatial maps. A 3 × 3 convolution produces one gain map, which is passed through a sigmoid and scaled by two:

EQUATION G = 2σ(Conv₃×₃([mean_c(F), max_c(F)])), (2)
EQUATION F′ = F × G. (3)

The multiplication in (3) is elementwise. The gain is shared across channels and has range [0, 2]. The convolution weights and bias start at zero, so the gain initially equals one and both classifiers have the same starting predictions. The gate adds 19 trainable parameters. Both heads used identical cached, unaugmented features, fixed training seed, Adam at 0.0001, batch size 128 and a maximum of five epochs. Training used early stopping, checkpointing and a reduction in learning rate based on validation loss. This tests the added spatial gate only; both variants retain the original MobileNetV3 channel attention.

### F. Evaluation protocol and explainability

Accuracy, precision, recall (sensitivity), specificity and F1-score were calculated from the confusion matrix at the fixed 0.5 threshold. ROC-AUC summarizes discrimination across thresholds. The original test partition was opened after the initial validation-based selection. Empirical ROC-AUC and 95% percentile intervals for test accuracy were calculated from the archived predictions using 1,000 bootstrap resamples of whole patient groups. The test results were not used to change the candidate selected earlier.

For the later supplementary comparisons, we used only the fixed validation partition. Reconstruction measures include mean squared error (MSE), mean absolute error (MAE), mean peak signal-to-noise ratio (PSNR) and structural similarity (SSIM). Near-zero latent activation was defined as an absolute activation below 0.001. Supplementary paired differences were estimated with 4,000 group bootstrap resamples (seed 42), preserving matched variants for each image and aggregating by the number of cells. The intervals describe exploratory variation across the observed groups, not fresh independent test results or multiplicity-adjusted significance tests.

We used Grad-CAM [13] on the final convolutional feature map to show regions contributing to a class prediction. For a binary classifier, the positive class logit or its negative is differentiated with respect to the feature map, depending on the explained class. Channel-level mean gradients weight the feature maps, followed by ReLU and normalization. The map is enlarged for display on the cell image. Unlike the learned spatial gain, Grad-CAM explains a specific output after prediction. Neither is a ground-truth parasite mask.

## IV. RESULTS

### A. Model selection and held-out test performance

On validation images the scratch CNN achieved 95.28% accuracy, MobileNetV3-Small achieved 95.76% and EfficientNet-B0 achieved 95.31%. Fine-tuning increased the selected MobileNet head-stage validation accuracy from 93.81% to 95.76%. EfficientNet-B0 improved from 92.61% to 95.31%. MobileNetV3-Small had the highest validation accuracy and recall of the three classifiers and the smallest checkpoint among the two transfer-learning models. We therefore locked it for deployment before opening the test partition. The foreground segmentation variant yielded 95.72%, slightly below the clean input result, so the clean input was retained.

TABLE II. VALIDATION PERFORMANCE (4,155 CELLS)
| Model | Acc. (%) | Recall (%) | F1 (%) | AUC |
|---|---:|---:|---:|---:|
| Basic CNN | 95.28 | 93.52 | 95.25 | 0.9880 |
| MobileNetV3-S | 95.76 | 95.05 | 95.78 | 0.9919 |
| EfficientNet-B0 | 95.31 | 94.24 | 95.30 | 0.9890 |

TABLE III. HELD-OUT TEST CLASSIFICATION (4,148 CELLS)
| Model | Acc. (%) | Prec. (%) | Recall (%) | F1 (%) | AUC |
|---|---:|---:|---:|---:|---:|
| Basic CNN | 97.23 | 97.53 | 96.92 | 97.23 | 0.9946 |
| MobileNetV3-S | 95.88 | 95.60 | 96.20 | 95.90 | 0.9913 |
| EfficientNet-B0 | 95.93 | 96.18 | 95.67 | 95.93 | 0.9907 |

The basic CNN produced the highest observed test accuracy (97.23%; grouped 95% interval 96.47% to 97.95%). EfficientNet-B0 achieved 95.93% (94.75% to 97.35%) and the selected MobileNetV3-Small achieved 95.88% (94.65% to 97.20%). MobileNet correctly classified 3,977 of 4,148 test cells: 2,001 true positives, 1,976 true negatives, 92 false positives and 79 false negatives. Specificity was 95.55%, compared with 97.53% for Basic CNN and 96.18% for EfficientNet-B0. Although the basic CNN performed best in this test, changing the selected model retrospectively would make the test set part of model selection. We retained MobileNetV3-Small for the demonstration.

FIGURE roc. Empirical ROC curves on the original locked test partition. All three classifiers have high AUC; the inset region shows differences at low false-positive rates.

### B. Sensitivity to synthetic corruption

Table IV reports the initial robustness test of the locked MobileNetV3-Small. Blur and brightness changes had smaller effects on accuracy than additive Gaussian noise at the prescribed levels. Gaussian noise increased false negatives from 79 to 777. The ordinary denoising autoencoder reduced the false negatives to 322 and recovered 12.87 percentage points of accuracy, but did not restore clean-image performance. These are controlled synthetic tests at fixed severity, not results for real poor-quality smears.

TABLE IV. TEST ROBUSTNESS OF SELECTED MOBILENETV3-SMALL
| Input condition | Acc. (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|
| Clean | 95.88 | 96.20 | 95.90 |
| Gaussian blur (σ = 1.2) | 95.61 | 94.81 | 95.59 |
| Brightness × 0.65 | 96.00 | 95.48 | 95.99 |
| Brightness × 1.35 | 95.18 | 96.83 | 95.27 |
| Gaussian noise (σ = 0.10) | 77.70 | 62.64 | 73.80 |
| Ordinary AE restored | 90.57 | 84.52 | 89.99 |

### C. Sparse autoencoder reconstruction and validation ablation

The ordinary and sparse autoencoders completed six epochs, with best reconstruction checkpoints at epochs five and six, respectively. The sparse model reduced mean reconstruction MSE from 0.000850 to 0.000670, an improvement of 21.2% relative to the ordinary autoencoder. Per-image mean PSNR increased from 30.80 to 31.96 dB, and SSIM from 0.9438 to 0.9578. Mean absolute latent activation decreased from 1.2647 to 0.0483, with 64.26% of latent values near zero compared with 8.95% for the ordinary model. MSE and sparsity therefore improved without reducing the number of latent elements or model parameters further.

TABLE V. RECONSTRUCTION QUALITY ON VALIDATION CELLS
| Metric | Noisy | Ordinary AE | Sparse AE |
|---|---:|---:|---:|
| MSE | 0.008151 | 0.000850 | 0.000670 |
| MAE | 0.06554 | 0.01383 | 0.01339 |
| PSNR (dB) | 20.89 | 30.80 | 31.96 |
| SSIM | 0.2132 | 0.9438 | 0.9578 |
| Near-zero code (%) | N/A | 8.95 | 64.26 |

FIGURE recon. Paired validation examples: clean image, Gaussian-corrupted image and ordinary and sparse autoencoder reconstructions. The upper example is uninfected and the lower example is parasitized.

TABLE VI. CLASSIFICATION AFTER VALIDATION PREPROCESSING
| Variant | Acc. (%) | Recall (%) | F1 (%) | AUC |
|---|---:|---:|---:|---:|
| Clean | 95.76 | 95.05 | 95.78 | 0.9919 |
| Noisy | 84.72 | 76.90 | 83.57 | 0.9262 |
| Ordinary AE | 93.62 | 90.29 | 93.47 | 0.9815 |
| Sparse AE | 93.72 | 91.00 | 93.61 | 0.9833 |

Sparse denoising improved validation accuracy by 9.00 percentage points relative to the noisy input and 0.096 points relative to the ordinary reconstruction. The latter difference corresponds to four additional correct classifications out of 4,155. Recall also increased by 0.714 points relative to the ordinary model, with 15 fewer infected cells missed but 11 additional false positives. The comparison shows a measurable reconstruction and sparsity improvement, rather than a large classification gain. These experiments use the validation split and cannot be described as new held-out test performance.

### D. Spatial attention ablation

Both heads reproduced the initial MobileNet probabilities to within 1.20 × 10⁻⁷ on the parity examples. With 73,985 parameters in the control head and 74,004 in the attention head, the difference was 19 parameters. Both runs stopped after three epochs and selected epoch one by validation loss. The attention head classified one more parasitized cell correctly and one fewer uninfected cell correctly than the trained control. Consequently, both attained 95.64% accuracy, with recall of 94.29% for the control and 94.33% for attention. The original classifier had marginally higher validation accuracy and recall than either retrained head.

TABLE VII. MATCHED ATTENTION VALIDATION COMPARISON
| Model | Acc. (%) | Recall (%) | F1 (%) | AUC |
|---|---:|---:|---:|---:|
| Original | 95.76 | 95.05 | 95.78 | 0.9919 |
| Control head | 95.64 | 94.29 | 95.63 | 0.9916 |
| Spatial attention | 95.64 | 94.33 | 95.63 | 0.9916 |

### E. Paired uncertainty analysis

Group-level resampling accounts for the fact that cells from the same patient group are related. The paired interval for sparse vs ordinary autoencoder accuracy crosses zero, whereas the intervals for the measured reconstruction and near-zero activation differences are above zero for PSNR and sparsity. The interval for the attention-control accuracy difference likewise includes zero. We therefore do not infer a reliable accuracy improvement from either small difference in this single validation experiment.

TABLE VIII. EXPLORATORY PAIRED VALIDATION DIFFERENCES
| Comparison and metric | Change | 95% interval |
|---|---:|---:|
| Sparse vs noisy, acc. (pp) | +9.001 | +5.825 to +11.275 |
| Sparse vs ordinary, acc. (pp) | +0.096 | −0.410 to +0.437 |
| Sparse vs ordinary, recall (pp) | +0.714 | −0.181 to +1.940 |
| Sparse vs ordinary, PSNR (dB) | +1.158 | +0.971 to +1.354 |
| Sparse vs ordinary, near-zero (pp) | +55.312 | +54.977 to +55.741 |
| Attention vs control, acc. (pp) | 0.000 | −0.079 to +0.073 |

Here pp denotes percentage points. Intervals are percentile group bootstrap estimates based on 30 paired validation groups and 4,000 resamples, not formal tests of new data.

### F. Explainability and inference export

Fig. 5 shows curated correctly classified test cells and the first recorded test example of each error type. Heatmaps visualize influential regions of the final convolutional feature representation. The false-positive example received a parasitized score of 0.7398, while the false-negative example received a score of 0.2815. The maps reveal which areas supported each predicted class but do not establish that the highlighted regions contain a parasite. Their low spatial resolution and dependence on the learned representation limit localization claims.

FIGURE gradcam. Test images and Grad-CAM overlays for two correct predictions, one false positive and one false negative. Labels describe true and predicted cell classes; selected examples are not a representative accuracy sample.

The selected MobileNetV3-Small has 1,013,105 parameters. ONNX and TensorFlow Lite exports occupied 4.07 MB and 4.06 MB respectively (decimal MB). They both agreed with the Keras classifier on 64 predetermined validation cells, with maximum probability differences of 3.49 × 10⁻⁶ (ONNX) and 5.19 × 10⁻⁶ (TensorFlow Lite). ONNX also preserved the feature map needed for class-logit attribution. Its median inference-only runtime was 1.84 ms in the recorded Colab export check; this is not an end-to-end browser or phone benchmark. The local browser demonstrator runs the ONNX classifier and derives Grad-CAM from its feature map and head weights. Desktop testing reproduced the recorded classes for two correct examples and a false-positive example. Public hosting and mobile-device performance remain to be verified.

## V. DISCUSSION

Three observations emerge from the study. First, a scratch CNN can compete with transfer learning on this data. It produced the best available test point estimates, while MobileNet was selected earlier because it performed best on the validation criteria used for the study. Both approaches merit comparison rather than assuming that the pretrained model must be superior. The selected model met the proposal's 95% point-estimate accuracy objective and the inference export was well below the 25 MB size target, but the accuracy uncertainty interval extends below 95%.

Second, the sparse penalty changed the behavior of the autoencoder in the expected direction. The latent tensor retained its dimensions, but far more values were inactive or nearly inactive. Under the evaluated noise condition, restoration improved classifier recall substantially relative to the corrupted input. Reconstruction quality improved relative to the ordinary autoencoder, although the downstream accuracy gain was very small and its group-bootstrap interval included zero. This suggests that image similarity and classification quality should be measured separately: a visually cleaner reconstruction need not preserve every parasite-related feature.

Third, spatial attention did not improve overall accuracy compared with the matched control. In the selected setup, the frozen 4 × 4 feature maps offer limited spatial resolution and the original backbone already contains channel attention. The slight recall shift warrants noting but is not sufficient evidence that the additional gate is beneficial. We did not use the test set to tune the gate or exploit its results to justify switching models. Future studies could compare earlier, higher-resolution feature layers and several independent training seeds under a prespecified protocol.

The published 89% ResNet results in [2] provide context, not a controlled head-to-head improvement claim. Exact reproduction of ResNet-101 on the identical group split and assessment on an independently collected, annotated dataset were proposed but not completed. This does not diminish the measurements reported here; it limits their scope. Likewise, the results cannot be directly compared with cell-level studies or studies using different evaluation folds.

### A. Limitations and reproducibility

This study uses a single public dataset of already segmented red blood cells. The class balance does not represent the prevalence of parasites in whole blood smears or patients. The results do not measure field-level parasite detection, quantification, species identification, patient-level diagnosis or real-world clinical outcomes. The exact hash audit prevents detected duplicate and group overlaps, not all possible near-duplicates or shared acquisition artifacts. The fixed synthetic corruption does not capture the full range of microscope, staining or preparation variation. The supplementary autoencoder and attention comparisons were performed after the original test evaluation, on validation data only, with one run per variant. The ordinary autoencoder was trained previously in a separate runtime. Grad-CAM and heuristic foreground masks lack expert pixel annotations. External validation, multiple seeds, calibration and prospective assessment are needed before making clinical or broader generalization claims.

The project stores the locked manifest, training notebooks, hyperparameters, checkpoint hashes, per-image predictions, loss histories and verified reports. The group assignments and source checks are deterministic for the archived dataset. All values in the tables come from the recorded experiments and derived statistics; the supplementary analysis can be recomputed from its archived prediction CSV files without retraining. The model is intended for educational research on individual cell crops, not clinical diagnosis.

## VI. CONCLUSION

We evaluated compact CNN classifiers, denoising autoencoders and an added spatial attention mechanism under a fixed patient-grouped split of the NIH malaria cell dataset. MobileNetV3-Small attained 95.88% locked-test accuracy with a 4.07 MB ONNX export, while the basic CNN attained 97.23% in the same test. Conventional denoising improved accuracy under artificial Gaussian corruption. The sparse autoencoder produced lower reconstruction error and much sparser latent activations on validation images, but its classification gains over the ordinary autoencoder were small. Additional spatial attention did not increase matched-control accuracy. These findings emphasize careful partitioning and paired comparisons as well as model size, reconstruction quality and interpretability. Independent external testing remains the most important next step.

## ACKNOWLEDGMENT

We thank AL Akram Chowdhury, Assistant Professor and instructor of the Neural Networks and Deep Learning course, for academic guidance. OpenAI ChatGPT assisted with implementation, analysis code, manuscript drafting and formatting. The reported numerical results were obtained from recorded Colab experiments and archived prediction data.

## REFERENCES

[1] S. Rajaraman et al., "Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear images," PeerJ, vol. 6, e4568, 2018. doi: 10.7717/peerj.4568.

[2] A. A. Laghari, W. Muhammad, M. L. Memon, A. Hussain, and A. Kumar, "Malaria parasite cell classification using transfer learning with state-of-the-art CNN architectures," Biology, vol. 14, no. 12, 1792, 2025. doi: 10.3390/biology14121792.

[3] K. M. F. Fuhad, J. F. Tuba, M. R. A. Sarker, S. Momen, N. Mohammed, and T. Rahman, "Deep learning based automatic malaria parasite detection from blood smear and its smartphone based application," Diagnostics, vol. 10, no. 5, 329, 2020. doi: 10.3390/diagnostics10050329.

[4] M. R. Islam et al., "Explainable transformer-based deep learning model for the detection of malaria parasites from blood cell images," Sensors, vol. 22, no. 12, 4358, 2022. doi: 10.3390/s22124358.

[5] P. A. Pattanaik, T. Swarnkar, and D. Swain, "Deep filter bridge for malaria identification and classification in microscopic blood smear images," Int. J. Adv. Intell. Paradigms, vol. 20, nos. 1/2, pp. 126-137, 2021. doi: 10.1504/IJAIP.2021.117611.

[6] L. Liang and B. Sun, "Towards an adversarially robust convolutional neural network for automated diagnosis of malaria infection from microscopy images," Biomed. Signal Process. Control, vol. 86, part C, 105362, 2023. doi: 10.1016/j.bspc.2023.105362.

[7] National Library of Medicine, Lister Hill National Center for Biomedical Communications, "Malaria cell images and patient ID mappings." [Online]. Available: https://data.lhncbc.nlm.nih.gov/public/Malaria/index.html

[8] A. Howard et al., "Searching for MobileNetV3," in Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV), 2019, pp. 1314-1324. doi: 10.1109/ICCV.2019.00140.

[9] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in Proc. Int. Conf. Machine Learning (ICML), PMLR, vol. 97, pp. 6105-6114, 2019. https://proceedings.mlr.press/v97/tan19a.html

[10] P. Vincent, H. Larochelle, Y. Bengio, and P.-A. Manzagol, "Extracting and composing robust features with denoising autoencoders," in Proc. 25th Int. Conf. Machine Learning (ICML), 2008, pp. 1096-1103. doi: 10.1145/1390156.1390294.

[11] I. Goodfellow, Y. Bengio, and A. Courville, Deep Learning, Cambridge, MA, USA: MIT Press, 2016, ch. 14. https://www.deeplearningbook.org/contents/autoencoders.html

[12] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional block attention module," in Proc. Eur. Conf. Computer Vision (ECCV), 2018, pp. 3-19. doi: 10.1007/978-3-030-01234-2_1.

[13] R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in Proc. IEEE Int. Conf. Computer Vision (ICCV), 2017, pp. 618-626. doi: 10.1109/ICCV.2017.74.
