"""Evaluate the frozen CP4 fixed mix on independent datasets and synthetic seeds."""

import argparse
import hashlib
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .cp3 import summarize
from .cp4 import evaluate
from .experiments import git_revision, git_worktree_dirty
from .pre_subspace import (
    ADBENCH_REV, ADBENCH_SOURCE, CACHE, DEFAULT_DIMENSIONS, HERE, MANIFEST, MODEL_CONFIGS,
    REAL_SEEDS, run_suite, verified_data,
)
from .pre_subspace_stats import validate_grid

HOLDOUT = HERE / "data/cp5_manifest.csv"
SEEDS = range(50, 70)
MODELS = ("original", "10_shuffled", "mix_fixed")
CONTRASTS = (("mix_fixed", "10_shuffled"), ("mix_fixed", "original"), ("10_shuffled", "original"))
DEFAULT_OUTPUT = Path("pairing/experiments/results/current/cp5")


def check_holdout(holdout, development):
    """Reject duplicate datasets and reuse of any development file."""
    for column in ("dataset", "file", "sha256"):
        ids = holdout[column].str.casefold()
        previous = development[column].str.casefold()
        if column == "file":
            ids = ids.str.rsplit("/", n=1).str[-1]
            previous = previous.str.rsplit("/", n=1).str[-1]
        if ids.duplicated().any() or ids.isin(previous).any():
            raise ValueError(f"Duplicate or development dataset in CP5 ({column})")


def run_unit(unit, suite, cache):
    selection = {"synthetic_seeds": [unit]} if suite == "synthetic" else {"real_datasets": [unit]}
    return list(run_suite(suite, cache, evaluate=partial(evaluate, assignments=("fixed",)),
                          manifest=HOLDOUT, source=ADBENCH_SOURCE, **selection))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["fetch", "real", "synthetic"])
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    manifest = pd.read_csv(HOLDOUT)
    check_holdout(manifest, pd.read_csv(MANIFEST))
    if args.suite == "fetch":
        for row in manifest.itertuples():
            verified_data(row, args.cache, download=True, source=ADBENCH_SOURCE)
        return

    revision, dirty = git_revision(), git_worktree_dirty()
    real = args.suite == "real"
    datasets = list(manifest.dataset) if real else [f"{d}D" for d in DEFAULT_DIMENSIONS]
    seeds = REAL_SEEDS if real else SEEDS
    run = partial(run_unit, suite=args.suite, cache=args.cache)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = pd.DataFrame(row for batch in pool.map(run, datasets if real else seeds) for row in batch)
    validate_grid(runs, datasets, range(3) if real else [0], seeds, models=MODELS)
    summary, effects = summarize(runs, args.suite, CONTRASTS)
    args.output.mkdir(parents=True, exist_ok=True)
    for label, frame in [("runs", runs), ("summary", summary), ("effects", effects)]:
        frame.to_csv(args.output / f"{args.suite}_{label}.csv", index=False)
    info = dict(revision=revision, worktree_dirty_at_start=dirty, suite=args.suite,
                candidate_revision="4ba72e7", models=MODELS, contrasts=CONTRASTS,
                base_parameters=MODEL_CONFIGS["original"]["parameters"], seeds=list(seeds),
                datasets=datasets, adbench_revision=ADBENCH_REV,
                manifest_sha256=hashlib.sha256(HOLDOUT.read_bytes()).hexdigest(),
                workers=args.workers, timing="per-process CPU seconds", python=platform.python_version(),
                threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
                packages={p: version(p) for p in ("aderh", "numpy", "scipy", "scikit-learn", "pandas")})
    (args.output / f"{args.suite}_metadata.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
