"""Reproduce the CP4 mixed-subspace development experiment."""

import argparse
import hashlib
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from pairing.subspace_pairing import MixedSubspaceADERH
from .cp3 import check_reference, run_unit, summarize
from .experiments import git_revision, git_worktree_dirty, scale_train_test
from .pre_subspace import (
    ADBENCH_REV, CACHE, CANDIDATE, DEFAULT_DIMENSIONS, MANIFEST, MODEL_CONFIGS,
    NEW_SEEDS, REAL_SEEDS, metric_row,
)
from .pre_subspace_stats import validate_grid

MODELS = ("original", "10_shuffled", "mix_fixed", "mix_lid", "mix_permuted")
CONTRASTS = (
    ("mix_fixed", "10_shuffled"), ("mix_lid", "mix_permuted"), ("mix_lid", "mix_fixed"),
    ("mix_lid", "10_shuffled"), ("mix_fixed", "original"), ("mix_lid", "original"),
)
DEFAULT_OUTPUT = Path("pairing/experiments/results/current/cp4")


def evaluate(dataset, X, y, train, test, split, seeds, *, assignments=("fixed", "lid", "permuted")):
    a, b, _ = scale_train_test(X[train], X[test])
    for seed in seeds:
        params = dict(**MODEL_CONFIGS["original"]["parameters"], random_state=seed)
        detectors = {
            "original": MODEL_CONFIGS["original"]["class"](**params),
            "10_shuffled": MODEL_CONFIGS[CANDIDATE]["class"](
                **MODEL_CONFIGS[CANDIDATE]["parameters"], random_state=seed),
            **{f"mix_{rule}": MixedSubspaceADERH(**params, assignment=rule)
               for rule in assignments},
        }
        fixed_scores = None
        for name, model in detectors.items():
            start = process_time()
            model.fit(a)
            fitted = process_time()
            scores = model.decision_function(b)
            end = process_time()
            row = metric_row(dataset, X.shape[1], len(train), y[test], split, seed, name, scores)
            if name == "10_shuffled":
                fixed_scores = scores
            if isinstance(model, MixedSubspaceADERH):
                if X.shape[1] <= min(model.BUDGETS):
                    np.testing.assert_array_equal(scores, fixed_scores)
                row.update(assignment_reason=model.assignment_reason_, n_valid_lid=model.n_valid_lid_,
                           mean_effective_features=model.effective_features_.mean())
                for size in model.BUDGETS:
                    medians = model.anchor_medians_[model.requested_features_ == size]
                    finite = medians[np.isfinite(medians)]
                    row[f"n_budget_{size}"] = len(medians)
                    row[f"median_anchor_lid_{size}"] = np.median(finite) if finite.size else np.nan
            else:
                row["mean_effective_features"] = X.shape[1] if name == "original" else model.subspace_dim_
            yield dict(**row, fit_cpu_s=fitted - start, score_cpu_s=end - fitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["real", "synthetic"])
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    revision, dirty = git_revision(), git_worktree_dirty()
    real = args.suite == "real"
    datasets = list(pd.read_csv(MANIFEST).dataset) if real else [f"{d}D" for d in DEFAULT_DIMENSIONS]
    seeds = REAL_SEEDS if real else NEW_SEEDS
    run = partial(run_unit, suite=args.suite, cache=args.cache, evaluate=evaluate)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = pd.DataFrame(row for batch in pool.map(run, datasets if real else seeds) for row in batch)
    validate_grid(runs, datasets, range(3) if real else [0], seeds, models=MODELS)
    check_reference(runs, args.suite)
    summary, effects = summarize(runs, args.suite, CONTRASTS)
    args.output.mkdir(parents=True, exist_ok=True)
    for label, frame in [("runs", runs), ("summary", summary), ("effects", effects)]:
        frame.to_csv(args.output / f"{args.suite}_{label}.csv", index=False)
    info = dict(revision=revision, worktree_dirty_at_start=dirty, suite=args.suite, models=MODELS,
                contrasts=CONTRASTS, budgets=MixedSubspaceADERH.BUDGETS, lid_k=MixedSubspaceADERH.LID_K,
                base_parameters=MODEL_CONFIGS["original"]["parameters"], seeds=list(seeds),
                baseline_revision="a15791d", reference_parity_atol=1e-12, adbench_revision=ADBENCH_REV,
                manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                workers=args.workers, timing="per-process CPU seconds", python=platform.python_version(),
                threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
                packages={p: version(p) for p in ("aderh", "numpy", "scipy", "scikit-learn", "pandas")})
    (args.output / f"{args.suite}_metadata.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
