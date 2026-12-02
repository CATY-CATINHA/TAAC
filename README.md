# LID-Adaptive Pairing for ADERH

Extension of **ADERH — Anomaly Detection by an Ensemble of Random Pairs of Hyperspheres** for improved robustness in high-dimensional data.

## Project Overview

ADERH is an unsupervised anomaly detection method based on ensembles of hyperspheres generated from random pairs of observations.

The original paper identifies **high dimensionality and distance concentration** as an important limitation: as the intrinsic dimensionality of the data increases, local neighborhoods may become less informative and the geometric cues used by ADERH may lose discriminative power.

This project investigates whether **Local Intrinsic Dimensionality (LID)** can be used to adapt the pair-selection mechanism of ADERH.

The main idea is to balance:

- **Local pairing**, which better preserves local structure;
- **Random pairing**, which preserves the original multi-scale behavior of ADERH.

Instead of using a fixed balance between both strategies, we aim to make the pairing policy adaptive to the local geometric complexity of the data.

## Current Status

The original baseline and the LID analysis are complete. Local, fixed-hybrid
and LID-adaptive variants are implemented. The pairing comparison is currently
being consolidated after a correction to partner-distance and radius alignment.

The historical pairing snapshots predate that correction. The results index
identifies those snapshots and the later checkpoint evaluations.
[`pairing/experiments/RESULTS_STATUS.md`](pairing/experiments/RESULTS_STATUS.md).

The current experiment contains an explicit `corrected_random` control to
separate implementation corrections from the effect of local pairing.
Phase 2 also contains radius-shuffling and training-only coverage-calibration
controls; these recover much of the corrected-random performance gap but do
not improve consistently on the original ADERH baseline.

Phase 2 now also contains a frozen ten-feature random-subspace candidate. It
is the first current implementation to improve materially on the baseline in
high ambient dimensions: held-out seeds confirm the strongest gain at 100D,
and the focused comparison extends the improvement to 200D and 500D. The
fixed candidate restores coverage in the synthetic experiment. The first
adaptive checkpoint uses median training LID to select the original model
or that fixed candidate. The comparison includes eleven real datasets and a
dimension-only control. [Checkpoint results](pairing/experiments/results/lid_gate_v1/README.md).

The final subspace checkpoint compared a fixed mix of 5, 10 and 20 features
with the ten-feature model and official ADERH on 14 new real datasets and
20 reserved synthetic seeds. The mix retained the high-dimensional synthetic
gain over ADERH. Its small development gain over ten features did not
replicate on the new real panel. The ten-feature model remains the reference
subspace variant. [CP5 validation report](pairing/experiments/results/cp5/README.md).

The development/validation split, exact results, remaining alternatives and
pre-registered success criteria are documented in [`fase2.md`](fase2.md).

---

## Proposed Method

The proposed method follows this pipeline:

```text
Input Data
    ↓
Estimate Local Intrinsic Dimensionality
    ↓
Determine Local / Random Pairing Balance
    ↓
Adaptive Pair Selection
    ↓
ADERH Hyperspheres
    ↓
Pitch + NDensity
    ↓
Anomaly Score
```

The adaptive pairing parameter is conceptually defined as:

```text
α(x) = f(LID(x))
```

where:

- higher `α(x)` means more local pairing;
- lower `α(x)` means more random pairing.

Two candidate policies are implemented: a fixed-count LID ranking and a
continuous rank-based probability with expected local proportion `alpha`.

---

## Research Question

> **Can Local Intrinsic Dimensionality guide ADERH's pair selection to balance local geometric fidelity and multi-scale random coverage in high-dimensional data?**

---

## Baseline Experiment

Before introducing the proposed method, a controlled experiment was conducted using the original ADERH implementation.

The experiment progressively adds irrelevant dimensions while keeping the informative structure fixed.

The results show that, under this controlled setting:

- distance contrast decreases as dimensionality increases;
- ADERH predictive performance deteriorates;
- hypersphere coverage collapses;
- at very high dimensionality, anomaly scores become indistinguishable.

The complete baseline experiment, implementation, results, and documentation are available in:

```text
baseline_experiment/
```

---

## Experimental Roadmap

The project is organized into the following stages:

### 1. ADERH Baseline — complete

Reproduce and characterize the original high-dimensional failure mode.

### 2. LID Analysis — complete

Estimate **Local Intrinsic Dimensionality** and study its relationship with:

- distance contrast;
- hypersphere coverage;
- ADERH predictive performance.

### 3. Local Pairing — implemented

Replace fully random partners with locally selected neighbors as an intermediate baseline.

### 4. Hybrid Pairing — implemented

Combine local and random pairing using a fixed parameter `α`.

### 5. LID-Adaptive Pairing — implemented

Define:

```text
α(x) = f(LID(x))
```

so that the pairing strategy adapts to local geometric complexity.

### 6. Evaluation and Ablation Studies — rerun required

Compare:

- Original ADERH;
- Corrected Random Pairing ADERH;
- Local Pairing ADERH;
- Fixed Hybrid Pairing ADERH;
- LID-Adaptive Pairing ADERH.

### 7. Explainability / Interpretability — not started

Analyze how:

- LID;
- adaptive pairing decisions;
- local/random pairing balance;
- feature contributions;

relate to the final anomaly score.

---

## Environment

The root `pyproject.toml` defines the complete development environment. Python
3.11 is the pinned development version (3.10–3.13 are supported):

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest
```

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python`.

Run the inexpensive corrected comparison before the full experiment:

```bash
.venv/bin/python -m pairing.experiments.experiments smoke
```

## Evaluation

The main evaluation metrics and diagnostics include:

- **ROC-AUC**;
- **Average Precision / AUC-PR**;
- **runtime**;
- **stability across random seeds**;
- **distance contrast**;
- **hypersphere coverage**;
- performance across different **ambient dimensionalities**;
- performance across different **intrinsic dimensionalities**.

Where appropriate, statistical comparisons will also be performed.

---

## Repository Structure

```text
.
├── baseline_experiment/    # Original ADERH dimensionality baseline
├── lid_analysis/           # LID estimation and diagnostic analysis
├── pairing/                # Pairing methods and comparison pipeline
│   └── experiments/        # Historical artifacts and new corrected runs
├── experiments/            # Reserved for future cross-component experiments
├── xai/                    # Planned explainability work
└── README.md
```

---

## Selected Paper

**Durani, W., Leiber, C., Durani, K., Plant, C., & Böhm, C. (2025).**  
*Anomaly Detection by an Ensemble of Random Pairs of Hyperspheres.*  
**NeurIPS 2025**

Paper:  
https://proceedings.neurips.cc/paper_files/paper/2025/hash/f2b6bc2104f6f4481eef101f6a32c085-Abstract-Conference.html

Official ADERH implementation:  
https://github.com/Walid10010/ADERH

---
