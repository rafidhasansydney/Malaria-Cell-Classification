# Malaria Detection with Deep Learning

Neural Networks and Deep Learning course project. The aim is to compare a basic CNN with transfer-learning models for binary classification of microscopic red blood cell images. This is an educational research prototype, not a validated medical diagnostic tool.

## Live demo

[MalariaLab research website](https://malaria-cell-classification-ebon.vercel.app/) — Vercel production deployment created. The live classifier is MobileNetV3-Small; additional sparse denoising and attention results are exploratory validation experiments, not new deployed classifiers.

## Team

- Rafid Hasan Sydney
- Dhiraj Dhar Dip
- Rubaath Ferdous
- Course instructor: AL Akram Chowdhury, Assistant Professor

## Current progress

Phase 1 completed on the official NIH dataset: 27,558 unique images, 19,255 train / 4,155 validation / 4,148 test, with no exact-pixel duplicates or cross-split patient overlap detected. See [verified report](results/phase1/dataset_report.json). Phase 2 completed on Colab GPU: the best Basic CNN checkpoint (epoch 24 of 25, minimum validation loss) achieved 95.28% validation accuracy and 0.9880 validation ROC-AUC. At this stage the held-out test set was reserved for Phase 5. See [training report](results/phase2/training_report.json).

Phase 3 completed on Colab GPU. MobileNetV3-Small achieved 95.76% validation accuracy, 95.05% recall and 0.9919 ROC-AUC; EfficientNet-B0 achieved 95.31% validation accuracy, 94.24% recall and 0.9890 ROC-AUC. MobileNetV3-Small is the leading validation candidate, with better accuracy and recall than the Basic CNN and a smaller checkpoint than EfficientNet-B0. At this stage the held-out test set remained reserved. See [actual validation comparison](results/phase3/validation_comparison.csv) and [Phase 3 training instructions](documentation/PHASE_3.md).

Phase 4 completed: the foreground segmentation retained 95.72% validation accuracy versus 95.76% on clean images. Under paired synthetic Gaussian noise, the frozen MobileNetV3-Small scored 84.72% before and 93.62% after denoising; reconstruction MSE decreased from 0.008151 to 0.000850. The clean input remains the leading validation choice for final classification. See [actual Phase 4 report](results/phase4/phase4_report.json) and [Phase 4 instructions](documentation/PHASE_4.md). This experiment used validation data only.

See [project phases](documentation/PROJECT_PLAN.md), [Phase 1 run instructions](documentation/PHASE_1.md), and [Phase 2 training instructions](documentation/PHASE_2.md).

Phase 5 completed on the untouched 4,148-image test partition (30 patient groups). All metrics were independently recalculated from archived predictions and matched the Colab report.

| Model | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Basic CNN | 97.23% | 97.53% | 96.92% | 97.23% | 0.9946 |
| MobileNetV3-Small | 95.88% | 95.60% | 96.20% | 95.90% | 0.9913 |
| EfficientNet-B0 | 95.93% | 96.18% | 95.67% | 95.93% | 0.9907 |

MobileNetV3-Small remains the locked deployment candidate, selected before testing; we do not switch to Basic CNN based on its higher test result. The selected model meets the proposal's 95% point-estimate accuracy goal; its patient-group bootstrap 95% accuracy interval is 94.65%–97.20%. Its ONNX export is 4.07 MB (decimal) and TFLite export is 4.06 MB, both below 25 MB. In Colab, both matched the original model's classification on all 64 predetermined validation examples; ONNX maximum probability difference was 0.00000349. Local checks verified the binary hashes, not a new inference run.

Synthetic noise reduced MobileNet accuracy to 77.70%; autoencoder denoising recovered it to 90.57%, still below clean test accuracy. Grad-CAM examples include correct infected/uninfected predictions and false-positive/false-negative cases. The optional adapted ResNet101 and independent BBBC041 evaluations remain unrun; no exact reproduction or clinical validation is claimed.

See [actual test report](results/phase5/final_test_report.json), [test comparison](results/phase5/test_comparison.csv), [robustness results](results/phase5/robustness_report.json), [export parity report](results/phase5/deployment/export_report.json), [verification](results/phase5/verification.json) and [Phase 5 documentation](documentation/PHASE_5.md). Phase 6 completed locally: MalariaLab is a light, research-focused dashboard with verified browser inference and Grad-CAM, interactive samples, upload, performance, experiment and methodology pages. Live desktop Chrome checks reproduced both curated sample predictions and the recorded false-positive example via upload. The initial public deployment was completed in Phase 7. The redesigned local showcase separates image analysis from research results; both reference predictions, Grad-CAM and mobile navigation were verified locally. The revised production deployment remains to be checked. See [website documentation](documentation/PHASE_6.md).

## Research paper

The research manuscript is prepared for course review, with 13 numbered references, experimental tables and figures, and explicit limitations. Read the [research paper (PDF)](documentation/research_paper/Malaria_Cell_Classification_Research_Paper.pdf) or its [editable manuscript](documentation/research_paper/manuscript.md). The paper is a course manuscript, not an accepted or peer-reviewed publication. The PDF can be rebuilt from the repository using `python -m src.build_research_paper` (requires ReportLab, Matplotlib, Pillow, and Times New Roman fonts).

## Data attribution

Courtesy of the U.S. National Library of Medicine. The original malaria dataset is available at https://data.lhncbc.nlm.nih.gov/public/Malaria/. Cite Rajaraman et al., PeerJ (2018), doi: 10.7717/peerj.4568. This repository contains only selected cropped cell examples, their derived research figures and numerical results for education, not a redistribution of the complete source dataset. No NIH/NLM endorsement is implied. The official download listing does not state an explicit redistribution license for the original cell archive; check the applicable source terms before broader reuse of the images.

## Repository structure

```text
proposal_malaria/                Original course proposal (kept locally; not published)
notebooks/01_Data_Preparation.ipynb  Colab phase 1 notebook
notebooks/02_Basic_CNN_Training.ipynb Colab phase 2 notebook
notebooks/03_Transfer_Learning.ipynb  Colab phase 3 notebook
notebooks/04_Segmentation_Autoencoder.ipynb Colab phase 4 notebook
notebooks/05_Final_Evaluation.ipynb Colab final evaluation and export
notebooks/05B_Optional_Proposal_Experiments.ipynb Optional proposal studies
src/malaria_data.py              Reusable data preparation module
src/basic_cnn.py                 Basic CNN training pipeline
src/transfer_learning.py         MobileNetV3-Small and EfficientNet-B0 fine-tuning
src/segmentation_autoencoder.py    Foreground segmentation and denoising experiment
src/final_evaluation.py         Held-out metrics, Grad-CAM, robustness, inference export
src/proposal_experiments.py      Adapted baseline and independent data evaluation
results/phase1/                  Verified dataset report, figures and small manifest archive
results/phase2/                  Actual CNN metrics, history, curves and validation predictions
results/phase3/                  Actual transfer-learning metrics and validation comparison
results/phase4/                  Actual segmentation, reconstruction and ablation results
results/phase5/                  Verified test outcomes, Grad-CAM, robustness and export reports
tests/test_malaria_data.py        Software tests (synthetic data)
tests/test_basic_cnn.py           Locked-split and metric tests
tests/test_transfer_learning.py   Stage selection, comparisons and model smoke test
tests/test_segmentation_autoencoder.py Segmentation and autoencoder tests
web/                             Research dashboard, verified browser ONNX model and showcase assets
src/prepare_web_assets.py         Reproduce public dashboard assets from verified results
documentation/                   Plan and instructions
requirements.txt                 Phase 1 dependencies
requirements-training.txt        TensorFlow training dependencies
```

The raw NIH data, local archives, generated manifests/checkpoints and credentials are excluded from Git. The intentional verified inference-only ONNX export in `web/assets/model/` is the exception, required to run the demo. The complete dataset is downloaded from the official source rather than copied into the repository.

The compact Phase 1 results ZIP is intentionally retained for reproducibility and contains no raw dataset archive; the generated working manifest remains excluded.

## Phase 1 quick start

Open `notebooks/01_Data_Preparation.ipynb` in Google Colab and run cells in order. It is self-contained and does not require a GitHub repository yet. Alternatively, from the repository root:

```bash
python -m pip install -r requirements.txt
python -m src.malaria_data
python -m unittest discover -s tests -v
```

## Phase 2 quick start

Open `notebooks/02_Basic_CNN_Training.ipynb` in Google Colab, select a GPU runtime, and run all cells. The notebook verifies the exact Phase 1 split, trains the Basic CNN from scratch, and exports a validation report and best checkpoint. It never tunes or evaluates on the held-out test partition. See the Phase 2 instructions for settings and optional persistent Drive checkpoints.

## Supplement A quick start

Supplement A completed and locally verified: sparse denoising scored 93.72% validation accuracy, 91.00% recall, 31.96 dB PSNR, and 64.26% near-zero latent activation. Ordinary denoising scored 93.62%, 90.29%, 30.80 dB and 8.95%, respectively. See `results/research/sparse_denoising/`. Open `notebooks/06A_Sparse_Denoising_Autoencoder.ipynb` with a T4 GPU in Colab, run all cells, and upload the verified `artifacts/research/sparse_denoising_checkpoints.zip` when requested in Step 3. The existing deployment candidate remains unchanged. Download the final `malaria_sparse_denoising_results.zip` after validation. See [Supplement A method and instructions](documentation/RESEARCH_SUPPLEMENT_A.md).

## Supplement B quick start

Open `notebooks/06B_Spatial_Attention.ipynb` in Colab with T4 GPU and upload the same `artifacts/research/sparse_denoising_checkpoints.zip` in Step 3. The notebook caches frozen backbone features once and compares matched control and spatial attention heads; no retraining of the backbone or re-evaluation of the Phase 5 test set. Download `malaria_attention_results.zip` after completion. Completed and verified: original validation accuracy 95.76%; matched control and added spatial attention both 95.64%. Spatial attention recovered one additional infected validation cell but misclassified one more uninfected cell, leaving accuracy unchanged. See [Supplement B](documentation/RESEARCH_SUPPLEMENT_B.md).

Supplement C: paired validation group-bootstrap analysis completed locally from verified prediction CSVs; see [research synthesis](documentation/RESEARCH_SUPPLEMENT_C.md) and `results/research/summary/paired_validation_effects.csv`. No fresh model training or test-set evaluation is required for this analysis.

## Website quick start

From the repository root:

```powershell
cd web
npm.cmd start
```

Open [http://localhost:4173](http://localhost:4173). Select a labeled example and press **Run analysis**. Inference and Grad-CAM are generated locally by the verified MobileNetV3-Small ONNX model. The first run may download ONNX Runtime Web from the pinned CDN; run `npm.cmd install` first for the local runtime. For the production static build, run `npm.cmd install` then `npm.cmd run build` in `web/`. No images are submitted to a prediction server.

See [Phase 6](documentation/PHASE_6.md) for actual browser tests, limitations and Vercel setup. The project remains an educational prototype and is not for clinical diagnosis.

## References

- [NIH/NLM malaria dataset index](https://data.lhncbc.nlm.nih.gov/public/Malaria/index.html)
- [NIH dataset documentation](https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html)
- Rajaraman et al. (2018). [Pre-trained convolutional neural networks as feature extractors toward improved Malaria parasite detection in thin blood smear images](https://doi.org/10.7717/peerj.4568).
- Laghari et al. (2025). [Malaria Parasite Cell Classification Using Transfer Learning with State-of-the-Art CNN Architectures](https://doi.org/10.3390/biology14121792).
