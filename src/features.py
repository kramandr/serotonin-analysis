"""Feature extraction for windowed photometry traces.

Two representations: the windowed samples themselves (for a regularised
linear model), and a small set of interpretable scalar descriptors (for a
tree ensemble).

Everything is computed within the supplied window, so the same code is valid
for the pre-event control window and the post-event window.
"""

from __future__ import annotations

import numpy as np

from .data import DT

SUMMARY_FEATURE_NAMES = [
    "mean",
    "std",
    "max",
    "min",
    "range",
    "auc",
    "time_to_max",
    "time_to_min",
    "slope",
    "net_change",
    "mean_q1",
    "mean_q2",
    "mean_q3",
    "mean_q4",
]


def summary_features(X: np.ndarray) -> np.ndarray:
    """Compute interpretable scalar features from windowed traces.

    Parameters
    ----------
    X : (n_trials, n_timepoints) array

    Returns
    -------
    (n_trials, len(SUMMARY_FEATURE_NAMES)) array
    """
    if X.ndim != 2:
        raise ValueError("X must be 2-dimensional")
    n_t = X.shape[1]
    t = np.arange(n_t) * DT

    feats = {
        "mean": X.mean(axis=1),
        "std": X.std(axis=1),
        "max": X.max(axis=1),
        "min": X.min(axis=1),
        "range": X.max(axis=1) - X.min(axis=1),
        "auc": np.trapezoid(X, dx=DT, axis=1),
        "time_to_max": t[X.argmax(axis=1)],
        "time_to_min": t[X.argmin(axis=1)],
        # least-squares slope, computed in closed form
        "slope": _slope(t, X),
        "net_change": X[:, -1] - X[:, 0],
    }

    quarters = np.array_split(np.arange(n_t), 4)
    for i, q in enumerate(quarters, start=1):
        feats[f"mean_q{i}"] = X[:, q].mean(axis=1)

    return np.column_stack([feats[name] for name in SUMMARY_FEATURE_NAMES])


def _slope(t: np.ndarray, X: np.ndarray) -> np.ndarray:
    t_c = t - t.mean()
    denom = (t_c ** 2).sum()
    return (X - X.mean(axis=1, keepdims=True)) @ t_c / denom


def baseline_correct(
    X_full: np.ndarray, baseline_idx: np.ndarray
) -> np.ndarray:
    """Subtract each trial's mean over ``baseline_idx`` from the whole trace.

    Applied to the *full* trace before windowing, so that the correction is
    independent of which analysis window is later selected. This matters:
    correcting inside the analysis window would trivially remove the signal
    from the pre-event control.
    """
    baseline = np.nanmean(X_full[:, baseline_idx], axis=1, keepdims=True)
    return X_full - baseline
