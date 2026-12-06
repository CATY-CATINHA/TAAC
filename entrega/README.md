# From Adaptive Pairing to Random Subspaces — ADERH in high dimensions

Self-contained notebook for the TAAC project (*Advanced Topics in Computational Learning*), extending
**ADERH — Anomaly Detection by an Ensemble of Random Pairs of Hyperspheres** (Durani et al., NeurIPS 2025).

The notebook consolidates the project experiments into one document. It first reproduces the failure mode of
ADERH when informative signal is diluted by irrelevant dimensions, then studies Local Intrinsic Dimensionality
(LID) as a possible guide for pairing, and finally evaluates radius controls and random feature subspaces as
a mitigation. The later sections also revisit the selected subspace variant on real datasets and independent
validation data. Negative and inconclusive results are reported explicitly.

Authors: Catarina Fernandes · Leonor Baía · Pedro Ferreira.

## What is in the package

```text
TAAC_ADERH_notebook.ipynb          the notebook (run it from this folder)
requirements.txt                   Python dependencies
README.md                          this file
data/                              everything the notebook reads (nothing is downloaded)
  adbench_manifest.csv             11 development datasets (SHA-256, shape, anomaly counts, published values)
  cp5_manifest.csv                 14 independent datasets used in CP5 validation
  adbench/                          the 25 ADBench .npz files
  repository_results/               raw run tables and paired-effect tables archived from the project repository
                                    (pre_subspace, lid_gate_v1, cp3, cp4, cp5)
```

`data/` must sit **next to the notebook**. The notebook runs offline. Before using an ADBench dataset, it checks
the `.npz` file against the SHA-256 checksum, shape, binary labels, anomaly count and finite values recorded in
the relevant manifest.

## Requirements

- Python 3.10–3.13 (developed with Python 3.11).
- `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scipy` and the official `aderh==1.0.0` package
  (see `requirements.txt`).
- The archived runs were produced with Python 3.11, `numpy 2.4.6`, `scipy 1.17.1`,
  `scikit-learn 1.9.1`, `pandas 2.3.3` and `aderh 1.0.0`. Other versions may work, but parity checks
  against archived results can report small differences.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
jupyter lab                        # open TAAC_ADERH_notebook.ipynb and use "Run All"
```

Run Jupyter from the directory containing both the notebook and `data/`, because the notebook uses the current
working directory as its project root.

## Running it: modes and computational cost

The notebook has three switches. Their settings are defined in the relevant setup cells.

### `USE_CACHED_RESULTS` (section 1.1)

- `False` (default): recomputes the baseline, LID and pairing experiments.
- `True`: reloads result files previously written under `results/` when the corresponding files exist.

### `QUICK_RUN` (section 2.2.0)

- `False` (default): runs the full grids for sections 1–3.2.
- `True`: reduces the grids in sections 2.2–3.2 to a small smoke-test configuration. For example, the pairing
  experiments use dimensions 2, 50 and 500 with seeds 0–1. It is intended to check that the code runs, not to
  produce the final experimental results.
- If `QUICK_RUN=True` and `RUN_MODE="full"`, the notebook changes `RUN_MODE` to `"quick"`.

### `RUN_MODE` (section 3.3.0)

Sections 3.3–3.7 contain the heaviest experiments (approximately 7,000 ensemble fits in total). The default is
`"repository"`:

| `RUN_MODE` | What happens | Cost |
|---|---|---|
| `"repository"` (**default**) | Loads the archived raw run tables from `data/repository_results/` and recomputes the tables, paired statistics and figures. It also checks recomputed effects against the archived effects. | Seconds |
| `"quick"` | Refits a reduced grid: three smallest real datasets, one split and two model seeds; for synthetic data, two seeds and three dimensionalities. Overlapping rows are compared with the archive. | A few minutes |
| `"full"` | Refits the full experiment grids and checks the results against the archive. | Hours |

`RUN_MODE` only controls sections 3.3–3.7. Sections 1–3.2 still run according to their own settings and cache switches.

Approximate costs with the defaults (`USE_CACHED_RESULTS=False`, `QUICK_RUN=False`, `RUN_MODE="repository"`):

| Sections | What runs | Approximate time |
|---|---|---|
| 1 | Original ADERH baseline: 8 dimensionalities × 10 seeds (80 fits) | A few minutes |
| 2.1 | LID estimation and analysis, reusing the Phase 1 results in memory | Under a minute |
| 2.2–2.6 | Corrected-random, local, fixed-hybrid and LID-adaptive pairing experiments | 10–15 minutes |
| 3.1–3.2 | Radius controls and random-subspace ADERH, including development and held-out synthetic seeds | Several minutes |
| 3.3–3.7 | Reanalysis of archived runs in repository mode; the WDBC reference and exploratory CP6-related cell may still fit models | Seconds to a few minutes |

For more comparable CPU timings, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before starting Jupyter.

## Notebook map

| Section | Content |
|---|---|
| 1 | Baseline: original ADERH as irrelevant dimensions are added (2–500D, 10 seeds) |
| 2.1 | MLE-LID estimation, estimator validation, point-level variation, relation to ADERH degradation and sensitivity to neighbourhood size `k` |
| 2.2 | Pairing framework, official ADERH pairing logic and corrected-random control |
| 2.3 | Local pairing |
| 2.4 | Fixed-hybrid pairing |
| 2.5 | LID-adaptive pairing |
| 2.6–2.7 | Evaluation, paired comparisons, pair-geometry diagnostics, runtime, conclusions and limitations |
| 3.1 | Radius controls: corrected random, shuffled radii and training-only coverage calibration |
| 3.2 | Random-subspace ADERH: development seeds 0–4, held-out seeds 5–9, eight-dimensional comparison and mechanism |
| 3.3 | Retest of the ten-feature pre-subspace variant on fresh synthetic seeds and 11 development real datasets |
| 3.4 | Global LID selection (CP1/CP2) |
| 3.5 | CP3: feature budget × radius assignment |
| 3.6 | CP4: mixing 5, 10 and 20 features inside one ensemble |
| 3.7 | CP5: independent validation on 14 new real datasets and synthetic seeds 50–69 |
| 3.8 | Complementarity and evidence against the phase success criteria; CP6 is documented as a proposal, not evaluated |

Development and confirmation are kept separate. The notebook checks that the 14 CP5 holdout datasets do not overlap
with the 11 development datasets by dataset name, filename or SHA-256 checksum.

## Main findings

- **The original ADERH degrades in high-dimensional spaces with irrelevant features.** As dimensionality increases,
  distance contrast and hypersphere coverage collapse; from around 200 dimensions, scores can stop ranking
  anomalies meaningfully in the controlled synthetic setting.
- **LID describes the degradation regime, but did not provide a useful pairing rule.** In the full feature space,
  nearest-neighbour information becomes weak. Local, fixed-hybrid and LID-adaptive pairing do not improve on
  the original ADERH.
- **Radius and representation details matter.** The corrected-random control and the radius experiments help
  separate the effect of pairing from differences in centre/radius construction and coverage.
- **Random feature subspaces mitigate the synthetic failure mode.** Restricting each estimator to a small random
  feature subset restores hypersphere coverage and improves detection in the controlled setting. The advantage
  is also observed on the independent synthetic seeds 50–69.
- **A general improvement on real data is not established.** Across the real-data panels, effects are heterogeneous
  and confidence intervals include zero. The original ADERH retains the highest ROC-AUC in the CP5 panel.
- **More elaborate adaptive or mixed variants did not establish an additional benefit.** LID-based global
  selection and anchor-wise feature-budget allocation did not improve on the fixed ten-feature reference; the
  CP4 mixture gain did not replicate in CP5.
- **CP6 remains unevaluated.** The rank-averaging ensemble of the original and pre-subspace models is a proposal
  only, not an experimental result.

The resulting reference choices are the official ADERH as the scientific baseline and the fixed ten-feature
pre-subspace variant as the reference subspace approach. The evidence supports the subspace method for the
controlled high-dimensional synthetic setting, not a claim of general superiority on real datasets.

## Outputs

The notebook writes CSV/JSON result tables and figures next to itself under:

- `results/baseline/` — section 1 baseline runs and summaries.
- `results/lid/` — section 2.1 LID estimates and diagnostics.
- `results/pairing/` — sections 2.2–2.6 pairing runs, summaries and paired effects.
- `results/radius_controls/` — section 3.1 radius-control results.
- `results/subspace/` — section 3.2 random-subspace results.
- `results/realdata/` — sections 3.3–3.8 real-data and synthetic validation results.

These directories are created by the notebook as needed. They are outputs, not part of the input data package.

## Troubleshooting

- **`FileNotFoundError` for `data/adbench_manifest.csv`**: the `data/` folder is not next to the notebook, or Jupyter
  was started from a different working directory. Start Jupyter in the folder containing both.
- **`FileNotFoundError` under `data/repository_results/`**: the archived repository run tables are missing or the
  `data/` package is incomplete. Restore the complete `repository_results/` directory.
- **"Unexpected checksum" or "Data disagree with the manifest"**: an ADBench `.npz` file is incomplete or differs
  from the manifest. Restore the original dataset file from the package; do not edit the manifest to bypass the check.
- **A parity check prints `DIFFERS`**: first check the installed `aderh`, `numpy`, `scipy` and `scikit-learn` versions.
  The archived runs were generated with the versions listed above. Numerical differences may also arise from
  library or platform changes.
- **A run is taking hours**: check that `RUN_MODE` is `"repository"` in section 3.3.0. `"full"` refits the large
  archived experiment grids.

## Reference

Durani, W., Leiber, C., Durani, K., Plant, C., & Böhm, C. (2025).
*Anomaly Detection by an Ensemble of Random Pairs of Hyperspheres.* NeurIPS 2025.
Official implementation: https://github.com/Walid10010/ADERH
