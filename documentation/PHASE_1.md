# Phase 1 — Google Colab instructions

1. Open https://colab.research.google.com/.
2. Select **File → Upload notebook** (or the Upload tab), then open `notebooks/01_Data_Preparation.ipynb` from this project.
3. Phase 1 does not require a GPU. Use a standard Python CPU runtime and Run all.
4. The notebook downloads the original NIH archive (~337 MiB) and two patient mapping CSVs, validates the expected 13,779 images per class, safely materializes the PNGs, removes identical pixel copies, and generates the grouped split. Allow time and adequate runtime disk space. If the official source is unavailable, download the three exact files from the [official directory](https://data.lhncbc.nlm.nih.gov/public/Malaria/index.html) and place them in the notebook's `RAW_DIR/downloads` before running preparation.
5. Inspect the actual report, chart and preprocessing examples. Split proportions are approximate because patients are kept together. The seed is 42. Uninfected = 0, Parasitized = 1.
6. Download `malaria_phase1_results.zip` using the final cell. It contains `manifest.csv`, `dataset_report.json`, `excluded_duplicates.csv` and two PNG figures. Keep it for Phase 2. The original compressed dataset is not part of the results ZIP. Colab-local files may disappear on runtime reset.

## Why the split is grouped

The official mapping identifies patient IDs. A conservative leading C-number links closely related image groups, including variants from different microscopes. The code merges both identifiers, searches seeded partitions for approximate 70/15/15 class balance, and rejects cross-split overlaps. Exact RGB-pixel duplicates are removed before splitting (all copies are excluded if labels conflict). Each split includes both classes; actual ratios and exclusion counts appear in the report. This does not guarantee removal of near-duplicate images.

## Preprocessing

Convert images to RGB, preserve aspect ratio while resizing and padding to 128×128, then normalize pixel values to [0, 1] for the basic CNN. Use mild flips, small rotations and brightness changes on training images only. Transfer-learning models may need different input size or normalization; their model-specific preprocessing is implemented in Phase 3. The notebook displays training examples, not test predictions.

## Acceptance checklist

- Both official classes found, with expected raw counts.
- Every image decodes and has a patient mapping.
- Duplicate audit written; no patients, conservative groups or exact pixel hashes overlap between splits.
- Both labels in all three splits.
- Manifest, report and plots exported from the actual dataset.
- Reuse the unchanged manifest throughout later model comparisons.

No training or model accuracy is part of this phase. Local synthetic tests are for validating software behavior, not evidence from the real data.
