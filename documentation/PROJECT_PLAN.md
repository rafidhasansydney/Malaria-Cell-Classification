# Final project roadmap

## Phase 1 — Dataset and image processing

**Deliverables:** NIH ZIP and patient mapping downloader, audited image manifest, reproducible patient-grouped train/validation/test split, duplicate audit, original/resized/normalized/augmented previews, dataset summary and Colab notebook. Completion gate: run the notebook on the official dataset and confirm all leakage checks pass.

## Phase 2 — Basic CNN and training infrastructure

Build a small CNN from scratch using convolution, activation, pooling, dropout and a classification head. Use the Phase 1 manifest, a training-only augmentation pipeline, fixed seed, loss and optimizer. Implement EarlyStopping, ModelCheckpoint and a learning-rate callback. Export training curves, validation metrics and saved best checkpoint. No test-set-based tuning.

## Phase 3 — Transfer learning and accuracy experiments

Train MobileNetV3 and EfficientNet-B0 with the same group partition. Freeze the pretrained feature extractor, train the head, then fine-tune selected layers with a lower learning rate. Use architecture-appropriate preprocessing, callbacks and validation to select settings. Optional paper-style ResNet baseline if GPU time allows. Record hyperparameters and run times.

## Phase 4 — Segmentation and autoencoder/decoder

Implement foreground segmentation of cropped cell images; visualize original, estimated mask and foreground. The NIH classification dataset does not provide expert parasite segmentation masks, so do not claim clinical segmentation accuracy. Train a convolutional denoising autoencoder on training images only; compare original, noisy and reconstructed images, reconstruction metrics and downstream classifier performance. Use validation to decide whether either method helps.

## Phase 5 — Final evaluation and explainability

Lock validation-selected models and thresholds before scoring the untouched test partition. Report accuracy, precision, recall/sensitivity, specificity, F1, ROC-AUC, confusion matrices, model size and measured latency. Compare with the published paper with split/protocol limitations stated. Generate genuine Grad-CAM maps, misclassification analysis and optional robustness experiments without retraining on test data. Export an inference model and verify prediction parity. The 95% target is a goal, not a guaranteed result.

Main evaluation completed. The 4,148-image test set, metrics, patient-group confidence intervals, robustness predictions and sample hashes were checked locally against the locked manifest. Both inference formats passed Colab parity checks. Separate optional proposal experiments remain available in `05B_Optional_Proposal_Experiments.ipynb` and are not yet run. See [Phase 5 results and instructions](PHASE_5.md).

## Phase 6 — Website and live showcase

Build a responsive research demo. Provide one officially labeled parasitized and one uninfected example drawn from the held-out test partition, additional sample browsing and suitable image upload. Show actual model output, confidence, model details, evaluation charts, preprocessing, segmentation, autoencoder and explanation outputs. Clearly differentiate precomputed research visualizations and live inference. No medical-diagnosis claims.

## Phase 7 — Deployment and repository

Test local inference first. Prefer a small verified browser inference export (e.g. ONNX) with Vercel frontend; use a Python inference service if conversion is unsuitable. Publish only intentional deployment artifacts or use a model release/storage link. Verify mobile/desktop demo and sample requests, update README with live link, and push the clean project to GitHub with meaningful commits. Keep credentials and full dataset out of Git.

## Phase 8 — Final submission and viva

Prepare final report, slides, reproducible Colab notebooks, experiment tables, screenshots, presentation script and viva guide. Explain every required technique and its actual outputs. Use the original proposal as the reference, not as proof of achieved accuracy. Test the complete classroom demonstration and keep an offline fallback.

## Status

Phase 1 completed with the official dataset: 27,558 unique images and no cross-split patient/group/exact-pixel overlaps. Verified results are stored in `results/phase1/`. Phase 2 completed: 25 training epochs, best checkpoint at epoch 24, 95.28% validation accuracy, 95.25% F1 and 0.9880 ROC-AUC. Phase 3 completed: MobileNetV3-Small (95.76% validation accuracy, 95.78% F1, 0.9919 ROC-AUC) and EfficientNet-B0 (95.31% validation accuracy, 95.30% F1, 0.9890 ROC-AUC); both models selected their seventh fine-tuning epoch. Phase 4 completed: six autoencoder epochs, best epoch 5; validation accuracy under synthetic noise improved from 84.72% to 93.62% after reconstruction. Segmentation gave 95.72%, slightly below the clean 95.76%. Use clean inputs for the locked final classifier comparison; segmentation and denoising are separate, honestly evaluated experiments. Reports and graphs are under `results/phase2/`, `results/phase3/` and `results/phase4/`; complete checkpoint archives are in the corresponding `artifacts/` folders (excluded from Git). Phase 5 completed on 4,148 locked test cells. Phase 6 completed locally, including browser prediction and Grad-CAM. Sparse denoising, spatial attention and paired comparisons were completed on validation, and the research manuscript was prepared. Phase 7: GitHub main pushed and initial [Vercel production deployment](https://malaria-cell-classification-ebon.vercel.app/) completed; refreshed showcase and live browser/mobile verification are pending. Phase 8: slides and viva preparation remain pending.
