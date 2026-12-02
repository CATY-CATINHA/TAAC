"""Compare balanced feature budgets with an anchor-based LID assignment."""

import numpy as np
from sklearn.utils import check_random_state

from lid_analysis.lid import estimate_lid
from .random_subspace_aderh import RandomSubspaceADERH


class MixedSubspaceADERH(RandomSubspaceADERH):
    """Use 5, 10 and 20 features in a single equally weighted ensemble."""

    BUDGETS = (5, 10, 20)
    LID_K = 20

    def __init__(self, n_estimators=256, n=18, contamination=0.1, random_state=None,
                 assignment="fixed"):
        super().__init__(n_estimators=n_estimators, n=n, contamination=contamination,
                         random_state=random_state, max_features=max(self.BUDGETS), shuffle_radii=True)
        self.assignment = assignment

    def _allocate_subspaces(self, X):
        if self.assignment not in ("fixed", "lid", "permuted"):
            raise ValueError("assignment must be fixed, lid or permuted")
        cyclic = np.resize(self.BUDGETS, self.n_estimators)
        self.requested_features_ = cyclic
        self.assignment_reason_ = "fixed"
        self.n_valid_lid_ = 0
        self.anchor_medians_ = np.full(self.n_estimators, np.nan)
        if self.assignment != "fixed":
            if X.shape[1] <= min(self.BUDGETS):
                self.assignment_reason_ = "same_effective_size"
            elif len(X) <= self.LID_K:
                self.assignment_reason_ = "insufficient_neighbours"
            else:
                self._assign_by_lid(X, cyclic)

        self.effective_features_ = np.minimum(self.requested_features_, X.shape[1])
        self._feature_indices = [np.empty(size, dtype=int) for size in self.effective_features_]
        self._centers = [None] * self.n_estimators

    def _assign_by_lid(self, X, cyclic):
        lid = estimate_lid(X, k=self.LID_K, allow_degenerate=True)
        valid = np.isfinite(lid)
        self.n_valid_lid_ = int(valid.sum())
        if not valid.any():
            self.assignment_reason_ = "undefined_lid"
            return

        for i, seed in enumerate(self._seeds):
            # First draw of the geometry RNG, identical to the anchors used in fit.
            anchors = check_random_state(seed).choice(len(X), self.n, replace=False)
            finite = lid[anchors[valid[anchors]]]
            if finite.size:
                self.anchor_medians_[i] = np.median(finite)
        rank_values = np.where(np.isfinite(self.anchor_medians_), self.anchor_medians_,
                               np.median(lid[valid]))
        if rank_values.min() == rank_values.max():
            self.assignment_reason_ = "constant_anchor_lid"
            return

        tie_seed, control_seed = np.random.SeedSequence(self._seeds).spawn(2)
        tie_break = np.random.default_rng(tie_seed).permutation(self.n_estimators)
        order = np.lexsort((tie_break, -rank_values))
        sizes = np.empty_like(cyclic)
        sizes[order] = np.sort(cyclic)
        if self.assignment == "permuted":
            sizes = np.random.default_rng(control_seed).permutation(sizes)
        self.requested_features_ = sizes
        self.assignment_reason_ = self.assignment
