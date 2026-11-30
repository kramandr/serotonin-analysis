"""Leave-one-session-out decoding with permutation-based nulls.

Cross-validation is grouped by session: the 5 sessions differ markedly in
behaviour (win rates 0.33-0.55, right-wheel rates 0.12-0.92), so a random
trial split lets a model exploit session identity instead of the signal.
``naive_stratified_cv`` computes the session-blind number for comparison
only.

Nulls are built by shuffling labels *within* session, preserving each
session's class proportions. p = (#{null >= observed} + 1) / (n + 1).

Models are deliberately small (n ~ 400 trials): a one-feature floor, a
regularised linear model, and a shallow tree ensemble.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import SUMMARY_FEATURE_NAMES, summary_features

RANDOM_STATE = 0


# --------------------------------------------------------------------------
# Model zoo
# --------------------------------------------------------------------------

def make_models() -> dict[str, tuple[object, str]]:
    """Return {name: (estimator, representation)}.

    ``representation`` is 'raw' (windowed samples) or 'summary'
    (interpretable scalars).
    """
    return {
        "mean_only": (
            Pipeline([
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ]),
            "mean_only",
        ),
        "logreg_raw": (
            Pipeline([
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=20, random_state=RANDOM_STATE)),
                ("clf", LogisticRegression(C=1.0, max_iter=5000)),
            ]),
            "raw",
        ),
        "hgb_summary": (
            # Deliberately small: 14 features, ~320 training trials per fold.
            # max_bins is reduced from the default 255 because the data
            # cannot support that resolution, and it makes the permutation
            # test tractable.
            HistGradientBoostingClassifier(
                max_depth=3,
                max_iter=60,
                early_stopping=False,
                learning_rate=0.15,
                max_bins=16,
                min_samples_leaf=10,
                l2_regularization=1.0,
                random_state=RANDOM_STATE,
            ),
            "summary",
        ),
    }


def represent(X: np.ndarray, representation: str) -> np.ndarray:
    if representation == "raw":
        return X
    if representation == "summary":
        return summary_features(X)
    if representation == "mean_only":
        return X.mean(axis=1, keepdims=True)
    raise ValueError(f"Unknown representation {representation!r}")


# --------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------

@dataclass
class CVResult:
    target: str
    window: str
    model: str
    fold_aucs: dict[str, float] = field(default_factory=dict)
    mean_auc: float = float("nan")
    pooled_auc: float = float("nan")
    n_trials: int = 0
    class_balance: float = float("nan")
    p_value: float | None = None
    n_permutations: int | None = None
    null_mean: float | None = None
    null_p95: float | None = None
    naive_cv_auc: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def leave_one_session_out(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    estimator,
) -> tuple[dict[str, float], np.ndarray]:
    """Run LOSO CV. Returns (per-fold AUC, out-of-fold predicted scores).

    A fold is skipped (NaN) if the held-out session contains only one class,
    since AUROC is undefined there.
    """
    oof = np.full(len(y), np.nan)
    fold_aucs: dict[str, float] = {}

    for sess in np.unique(groups):
        test = groups == sess
        train = ~test
        if len(np.unique(y[train])) < 2:
            fold_aucs[str(sess)] = float("nan")
            continue

        model = clone(estimator)
        model.fit(X[train], y[train])
        scores = model.predict_proba(X[test])[:, 1]
        oof[test] = scores

        if len(np.unique(y[test])) < 2:
            fold_aucs[str(sess)] = float("nan")
        else:
            fold_aucs[str(sess)] = float(roc_auc_score(y[test], scores))

    return fold_aucs, oof


def naive_stratified_cv(
    X: np.ndarray,
    y: np.ndarray,
    estimator,
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
) -> float:
    """Session-blind stratified k-fold CV, for comparison only.

    Trials from a session appear in both train and test, so the model can
    key on session identity. The gap against LOSO measures how much apparent
    performance comes from session structure.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    for train, test in skf.split(X, y):
        model = clone(estimator)
        model.fit(X[train], y[train])
        oof[test] = model.predict_proba(X[test])[:, 1]
    return float(roc_auc_score(y, oof))


def mean_auc(fold_aucs: dict[str, float]) -> float:
    vals = [v for v in fold_aucs.values() if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


#: Backwards-compatible private alias.
_mean_auc = mean_auc


def permutation_chunk(
    Z: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    estimator,
    n: int,
    seed: int,
    n_jobs: int = -1,
) -> np.ndarray:
    """Compute ``n`` permutation-null AUROCs, shuffling within session.

    Chunks are seeded independently, so an interrupted run resumes without
    changing the resulting null.
    """
    rng = np.random.default_rng(seed)
    perms = [_shuffle_within_groups(y, groups, rng) for _ in range(n)]

    def _one(y_perm):
        folds, _ = leave_one_session_out(Z, y_perm, groups, estimator)
        return mean_auc(folds)

    # Threads, not processes: each task is short and the process backend
    # deadlocks on constrained machines. scikit-learn releases the GIL in
    # its compiled inner loops, so threading still helps.
    return np.asarray(
        Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_one)(yp) for yp in perms)
    )


def _shuffle_within_groups(
    y: np.ndarray, groups: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    y_perm = y.copy()
    for sess in np.unique(groups):
        m = groups == sess
        y_perm[m] = rng.permutation(y[m])
    return y_perm


def evaluate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    estimator,
    representation: str,
    target: str,
    window_name: str,
    model_name: str,
    n_permutations: int = 0,
    seed: int = RANDOM_STATE,
    include_naive: bool = True,
    n_jobs: int = -1,
) -> CVResult:
    """Full evaluation of one (target, window, model) combination."""
    Z = represent(X, representation)

    fold_aucs, oof = leave_one_session_out(Z, y, groups, estimator)
    observed = _mean_auc(fold_aucs)

    valid = ~np.isnan(oof)
    pooled = (
        float(roc_auc_score(y[valid], oof[valid]))
        if len(np.unique(y[valid])) > 1
        else float("nan")
    )

    result = CVResult(
        target=target,
        window=window_name,
        model=model_name,
        fold_aucs=fold_aucs,
        mean_auc=observed,
        pooled_auc=pooled,
        n_trials=int(len(y)),
        class_balance=float(y.mean()),
    )

    if include_naive:
        result.naive_cv_auc = naive_stratified_cv(Z, y, estimator, seed=seed)

    if n_permutations > 0 and not np.isnan(observed):
        null = permutation_chunk(
            Z, y, groups, estimator, n_permutations, seed=seed, n_jobs=n_jobs
        )
        null = null[~np.isnan(null)]
        # (#{null >= observed} + 1) / (n + 1) -- the +1 keeps p > 0.
        result.p_value = float((np.sum(null >= observed) + 1) / (len(null) + 1))
        result.n_permutations = int(len(null))
        result.null_mean = float(null.mean())
        result.null_p95 = float(np.percentile(null, 95))

    return result
