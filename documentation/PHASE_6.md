# Phase 6 — MalariaLab website showcase

**Status:** Dark research dashboard built; desktop Chrome live inference and navigation verified. Vercel deployment and mobile-device verification remain part of Phase 7.

## Run locally

Open PowerShell at the repository root and use:

```powershell
cd web
npm.cmd start
```

Open `http://localhost:4173`. The standalone Node server needs no framework or npm install for the interface. The model runs locally via ONNX Runtime Web. On first analysis the runtime may load from the pinned CDN if not installed locally. No image is transmitted for classification. For an internet-independent runtime, install the pinned dependency while online:

```powershell
cd web
npm.cmd install
npm.cmd start
```

Use Infected / Uninfected → Run analysis, or upload a cropped PNG, JPEG or WebP red blood cell. All prediction scores and Grad-CAM overlays in Analyze are produced by the verified model, not hardcoded. Experiments and performance pages show recorded Colab research outputs and clearly label them as such. Scores are not clinical diagnostic probabilities.

## Actual Chrome checks (22 December 2026)

| Input | Live browser result | Observed class score (rounded) | Notes |
|---|---|---:|---|
| Curated parasitized test cell | Parasitized | 100.00% rounded | Same predicted class as Colab; nonzero live Grad-CAM. |
| Curated uninfected test cell | Uninfected | 99.91% | Same predicted class as Colab; nonzero live Grad-CAM. |
| Uploaded held-out false-positive cell | Parasitized | 73.98% | Consistent with the known Colab error (true label Uninfected); upload correctly does not claim ground truth. |

Inference-only times observed on the local Chrome device were approximately 104 ms on first prediction and 51–65 ms on later predictions; these are sample measurements, not benchmark averages. Both labeled sample predictions agreed with the archived class and the probability difference was within the app's 0.02 demonstration tolerance. No claim of full browser parity over all 4,148 cells is made. The first run loaded ONNX Runtime Web 1.22.0 from the pinned jsDelivr CDN. Desktop pages and data were visually checked. Four unit tests cover padding/normalization, downsampling, transparent input, class-logit Grad-CAM and verified model asset hashes. Mobile responsive styles are provided but have not yet been device-tested.

## Implementation

- `web/index.html`, `styles.css`, `app.js`: responsive dark dashboard; sample selection; upload; four research views.
- `web/inference.js`: aspect-preserving antialiased RGB resize, normalized float32 NHWC input, verified ONNX inference and class-specific Grad-CAM derived analytically from the feature map and dense-head weights. The browser's displayed heatmap colors need not be pixel-identical to Matplotlib. Model checksum and head checksum are verified before inference.
- `web/assets/model/`: the 4.07 MB verified ONNX export and the lightweight Grad-CAM head weights needed for live inference. Only the intentional deployment ONNX model is allowed into Git; training checkpoints remain ignored.
- `web/assets/research.json`, `samples/`, `charts/`: compact derived research assets generated with `python -m src.prepare_web_assets` from archived evidence, excluding unnecessary raw dataset records.
- `web/tests/`: pure JavaScript tests (`npm.cmd test`).

## Deployment preparation (Phase 7)

The Vercel-ready project root is `web/`. Use a standard **Other** framework preset, build command `npm run build`, output directory `dist`, and install command `npm install`. The build script copies the static app and same-version local WASM runtime into the output. Dependency installation was blocked by this environment's npm network permission, so the local npm-build path has not yet been end-to-end tested. CDN-backed live browser inference **was** verified. Before public deployment, confirm sample-data redistribution terms, run the dependency install/build, and test the actual Vercel URL and phone layout. Do not publish the large NIH source archive or training model checkpoints.
