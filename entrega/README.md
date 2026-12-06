# From Adaptive Pairing to Random Subspaces — ADERH in high dimensions

Self-contained notebook for the TAAC project (*Advanced Topics in Computational Learning*), an extension of
**ADERH — Anomaly Detection by an Ensemble of Random Pairs of Hyperspheres** (Durani et al., NeurIPS 2025).

The notebook condenses the project repository into one document. It reproduces a failure mode of ADERH
(signal diluted by many irrelevant dimensions), tests Local Intrinsic Dimensionality (LID) to adapt the pairing,
and evaluates random feature subspaces as a mitigation. Every table and figure is produced by the code in the
notebook, and the negative results are kept explicit.

Authors: Catarina Fernandes · Leonor Baía · Pedro Ferreira.

## What is in the package

```
TAAC_ADERH_notebook_merged.ipynb   the notebook (run it from this folder)
requirements.txt                   Python dependencies
README.md                          this file
data/                              everything the notebook reads (nothing is downloaded)
  adbench_manifest.csv             11 development datasets (SHA-256, shape, anomaly counts, published values)
  cp5_manifest.csv                 14 independent datasets used in the final validation
  adbench/                         the 25 ADBench .npz files
  repository_results/              raw run tables archived from the project repository
                                   (pre_subspace, lid_gate_v1, cp3, cp4, cp5)
```

`data/` must sit **next to the notebook**. The notebook works offline; each `.npz` file is checked against the
SHA-256, shape and anomaly count of its manifest before use.

## Requirements

- Python 3.10–3.13 (developed with 3.11).
- `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scipy` and the official `aderh==1.0.0` (see `requirements.txt`).
- The archived runs were produced with Python 3.11, `numpy 2.4.6`, `scipy 1.17.1`, `scikit-learn 1.9.1`,
  `pandas 2.3.3` and `aderh 1.0.0`. Other versions usually work, but the checks against the archived results
  (tolerance 1e-12) may then report differences.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                        # open the notebook and use "Run All"
```

## Running it: modes and cost

Sections 1 to 3.2 always fit their (small) experiments. Sections 3.3 to 3.7 correspond to roughly 7,000 ensemble
fits (hours of CPU), so a mode switch is provided. It is set in the cell of section **3.3.0**:

| `RUN_MODE` | What happens | Cost |
|---|---|---|
| `"repository"` (**default**) | Loads the raw run tables archived in `data/repository_results/` and recomputes **all** tables, statistics and figures from them. The recomputed paired effects are compared with the archived ones. | seconds |
| `"quick"` | Refits a reduced grid here (3 smallest datasets × 1 split × 2 seeds; 2 synthetic seeds × dimensionalities 2, 20, 100) and compares the overlapping rows with the archive (tolerance 1e-12). Checks that the installed `aderh` reproduces the repository. | a few minutes |
| `"full"` | Refits everything and checks it against the archive. | hours |

Two further switches:

- `QUICK_RUN` (section 2.2.0): reduced grids for sections 2.2 to 3.2, to check that everything runs. It also turns
  `"full"` into `"quick"`. Leave it `False` for the final run.
- `USE_CACHED_RESULTS` (section 1.1): reloads result files written by a previous run of this notebook instead of
  recomputing them.

Approximate cost with the defaults (`QUICK_RUN = False`, `RUN_MODE = "repository"`):

| Sections | What runs | Time |
|---|---|---|
| 1 | baseline, 80 ADERH fits | a few minutes |
| 2.1 | LID analysis | under a minute |
| 2.2–2.6 | pairing variants, about 800 fits | 10–15 minutes |
| 3.1–3.2 | radius controls and random subspaces (about 340 fits) | several minutes |
| 3.3–3.8 | recomputed from the archive; two cells still fit models (WDBC reference, exploratory CP6) | seconds to a few minutes |

For comparable CPU times, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before starting Jupyter.

## Notebook map

| Section | Content |
|---|---|
| 1 | Baseline: original ADERH when irrelevant dimensions are added (2 to 500D, 10 seeds) |
| 2 | LID estimation and its relation to ADERH's degradation; Local, fixed-hybrid and LID-adaptive pairing |
| 3.1 | Radius controls: corrected random, shuffled radii, training-only coverage calibration |
| 3.2 | Random-subspace ADERH: development (seeds 0–4), validation (5–9), eight-dimensional comparison, mechanism |
| 3.3 | Retest of the frozen ten-feature model (*pre-subspace*) on fresh seeds and 11 real datasets |
| 3.4 | Global LID gate (CP1/CP2) |
| 3.5 | CP3: feature budget × radius assignment |
| 3.6 | CP4: mixing 5, 10 and 20 features inside one ensemble |
| 3.7 | CP5: independent validation on 14 new real datasets and synthetic seeds 50–69 |
| 3.8 | Complementarity of the original and the pre-subspace; evidence against the success criteria |

Development and confirmation are kept apart: each choice is frozen before the next held-out evaluation, and the
CP5 holdout datasets are checked for overlap with the development ones (name, file and SHA-256).

## Main findings

- ADERH collapses when the useful signal is diluted by many irrelevant dimensions: hypersphere coverage disappears
  and from about 200D the scores no longer rank anomalies.
- In the full space, kNN stops being informative already at low dimensions, so Local, Hybrid and LID-adaptive pairing
  do not improve on ADERH. LID tracks the regime of degradation, but did not add predictive value as a selector
  or allocator.
- Random feature subspaces (≤ 10 features per estimator, shuffled radii) restore coverage and improve detection in
  the controlled synthetic regime, and this replicated on the reserved seeds 50–69.
- On real datasets no variant is shown to be generally better than the original ADERH: the effects are
  heterogeneous and the confidence intervals include zero.

## Outputs

Result tables and metadata are written next to the notebook:
`results/baseline/`, `results/lid/`, `results/pairing/`, `results/radius_controls/`, `results/subspace/` and
`results/realdata/`.

## Troubleshooting

- **`FileNotFoundError` for `data/adbench_manifest.csv`**: the `data/` folder is not next to the notebook, or the
  notebook was opened from a different working directory. Start Jupyter from the folder that contains both.
- **"Unexpected checksum" or "Data disagree with the manifest"**: a `.npz` file was altered or is incomplete.
  Replace it with the original from the package.
- **A parity check prints `DIFFERS`**: usually different `aderh`, `numpy` or `scikit-learn` versions. The
  conclusions are unaffected, but the numbers may differ slightly from those in the text.

## Reference

Durani, W., Leiber, C., Durani, K., Plant, C., & Böhm, C. (2025). *Anomaly Detection by an Ensemble of Random
Pairs of Hyperspheres.* NeurIPS 2025. Official implementation: https://github.com/Walid10010/ADERH