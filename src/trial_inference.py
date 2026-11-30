"""Session-aware randomisation and descriptive paired comparisons.

Conditional permutations preserve the exact joint distribution of the four
binary history labels and the target in each session. They test Y independent
of signal given history, assuming exchangeability within these strata. They
do not preserve serial dependence. Circular shifts are a separate sensitivity
analysis requiring approximate stationarity; neither null is assumption-free.
"""
from __future__ import annotations

import numpy as np


def history_strata(groups, history):
    history = np.asarray(history)
    if history.shape != (len(groups), 4) or not np.isin(history, [0, 1]).all():
        raise ValueError("Expected four binary history columns")
    codes = (history.astype(int) * (2 ** np.arange(4))).sum(axis=1)
    return np.asarray([f"{g}:{c}" for g, c in zip(groups, codes)])


def permutation_index(groups, history, kind, seed, iteration):
    if kind not in ("label", "conditional", "circular"):
        raise ValueError(f"Unknown null: {kind}")
    rng = np.random.default_rng([seed, {"label": 1, "conditional": 2, "circular": 3}[kind], iteration])
    strata = history_strata(groups, history) if kind == "conditional" else groups
    idx = np.arange(len(groups))
    for group in np.unique(strata):
        pos = np.flatnonzero(strata == group)
        # Include identity rotations: all cyclic shifts form the null group.
        idx[pos] = (np.roll(pos, int(rng.integers(len(pos)))) if kind == "circular"
                    else rng.permutation(pos))
    return idx


def permutation_p(observed, null):
    observed, null = np.asarray(observed), np.asarray(null)
    if null.ndim != 2 or null.shape[1] != len(observed) or not len(null):
        raise ValueError("Need complete permutation rows matching observed tests")
    if not np.isfinite(null).all() or not np.isfinite(observed).all():
        raise ValueError("Non-finite statistics cannot enter a permutation family")
    p = (1 + (null >= observed).sum(axis=0)) / (len(null) + 1)
    fwer = (1 + (null.max(axis=1)[:, None] >= observed).sum(axis=0)) / (len(null) + 1)
    return p, fwer


def paired_session_interval(deltas, seed=28, n_boot=10000):
    """Descriptive resampling of session differences, not a confirmatory CI.

    LOSO fits share training data and five sessions are very few; this range
    must not be treated as independent replication or proof of equivalence.
    """
    deltas = np.asarray(deltas, float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(deltas, size=(n_boot, len(deltas)), replace=True).mean(axis=1)
    return np.quantile(boot, [.025, .975])
