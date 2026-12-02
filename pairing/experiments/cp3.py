"""Reproduce the crossed feature-budget and radius-assignment experiment."""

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

import pandas as pd

from pairing.subspace_pairing import RandomSubspaceADERH
from .experiments import git_revision, git_worktree_dirty, scale_train_test
from .pre_subspace import (
    ADBENCH_REV, CACHE, CANDIDATE, DEFAULT_DIMENSIONS, HERE, MANIFEST, MODEL_CONFIGS,
    NEW_SEEDS, REAL_SEEDS, metric_row, run_suite,
)
from .pre_subspace_stats import METRICS, holm, paired_difference, validate_grid

BUDGETS = (5, 10, 20, "all")
RADII = ("aligned", "shuffled")
CELLS = [(f"{size}_{mode}", size, mode) for size in BUDGETS for mode in RADII]
MODELS = ["original", *(name for name, _, _ in CELLS)]
CONTRASTS = (
    [(f"{size}_{mode}", f"all_{mode}") for size in (5, 10, 20) for mode in RADII]
    + [(f"{size}_shuffled", f"{size}_aligned") for size in BUDGETS]
    + [(f"{size}_shuffled", "10_shuffled") for size in (5, 20)]
)
DEFAULT_OUTPUT = Path("pairing/experiments/results/current/cp3")


def evaluate(dataset, X, y, train, test, split, seeds):
    a, b, _ = scale_train_test(X[train], X[test])
    d = X.shape[1]
    for seed in seeds:
        params = dict(**MODEL_CONFIGS["original"]["parameters"], random_state=seed)
        measured = {}
        for name, budget, mode in [("original", "all", "official"), *CELLS]:
            dimension = d if budget == "all" else min(d, budget)
            key = (dimension, mode)
            if key not in measured:
                detector = (MODEL_CONFIGS["original"]["class"](**params) if mode == "official"
                            else RandomSubspaceADERH(**params, max_features=dimension,
                                                     shuffle_radii=mode == "shuffled"))
                start = process_time()
                detector.fit(a)
                fitted = process_time()
                scores = detector.decision_function(b)
                end = process_time()
                row = metric_row(dataset, d, len(train), y[test], split, seed, name, scores)
                measured[key] = dict(**row, fit_cpu_s=fitted - start, score_cpu_s=end - fitted,
                                     effective_features=dimension, radius_mode=mode, timed_model=name)
            yield {**measured[key], "model": name}


def run_unit(unit, suite, cache, evaluate=evaluate):
    selection = {"synthetic_seeds": [unit]} if suite == "synthetic" else {"real_datasets": [unit]}
    return list(run_suite(suite, cache, evaluate=evaluate, **selection))


def check_reference(runs, suite):
    reference = pd.read_csv(HERE / f"results/pre_subspace/{suite}_runs.csv")
    keys = ["dataset", "split", "seed", "model"]
    cols = [*METRICS, "uncovered_fraction", "n_train", "n_test", "test_anomalies"]
    subset = runs[runs.model.isin(["original", "10_shuffled"])].copy()
    subset["model"] = subset.model.replace({"10_shuffled": CANDIDATE})
    pd.testing.assert_frame_equal(subset.set_index(keys)[cols].sort_index(),
                                  reference.set_index(keys)[cols].sort_index(), rtol=0, atol=1e-12)


def summarize(runs, suite, contrasts=CONTRASTS):
    measures = [*METRICS, "coverage", "fit_cpu_s", "score_cpu_s"]
    enriched = runs.assign(coverage=1 - runs.uncovered_fraction)
    summary = enriched.groupby(["dataset", "model"])[measures].mean().reset_index()
    if suite == "real":
        panel = summary.groupby("model")[measures].mean().reset_index().assign(dataset="panel")
        summary = pd.concat([summary, panel], ignore_index=True)
    effects = []
    groups = runs.groupby("dataset") if suite == "synthetic" else [("panel", runs)]
    for dataset, group in groups:
        for metric in METRICS:
            scores = group.pivot(index=["dataset", "split", "seed"], columns="model", values=metric)
            if suite == "real":
                scores = scores.groupby(level="dataset").mean()
            for candidate, control in contrasts:
                delta = (scores[candidate] - scores[control]).to_numpy()
                effects.append(dict(dataset=dataset, metric=metric, candidate=candidate,
                                    control=control, **paired_difference(delta)))
    effects = pd.DataFrame(effects)
    effects["sign_p_holm"] = holm(effects.sign_p)
    return summary, effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["real", "synthetic"])
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    suite = args.suite
    revision, dirty = git_revision(), git_worktree_dirty()
    datasets = list(pd.read_csv(MANIFEST).dataset)
    units = list(NEW_SEEDS) if suite == "synthetic" else datasets
    run = partial(run_unit, suite=suite, cache=args.cache)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = pd.DataFrame(row for batch in pool.map(run, units) for row in batch)
    if suite == "real":
        validate_grid(runs, datasets, range(3), REAL_SEEDS, models=MODELS)
    else:
        validate_grid(runs, [f"{d}D" for d in DEFAULT_DIMENSIONS], [0], NEW_SEEDS, models=MODELS)
    check_reference(runs, suite)
    summary, effects = summarize(runs, suite)
    args.output.mkdir(parents=True, exist_ok=True)
    for label, frame in [("runs", runs), ("summary", summary), ("effects", effects)]:
        frame.to_csv(args.output / f"{suite}_{label}.csv", index=False)
    info = dict(revision=revision, worktree_dirty_at_start=dirty, suite=suite,
                baseline_revision="a15791d", models=MODELS, budgets=BUDGETS,
                base_parameters=MODEL_CONFIGS["original"]["parameters"], seeds=list(
                    REAL_SEEDS if suite == "real" else NEW_SEEDS), reference_parity_atol=1e-12,
                adbench_revision=ADBENCH_REV, manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                workers=args.workers, timing="per-process CPU seconds", python=platform.python_version(),
                threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
                packages={p: version(p) for p in ("aderh", "numpy", "scipy", "scikit-learn", "pandas")})
    (args.output / f"{suite}_metadata.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
