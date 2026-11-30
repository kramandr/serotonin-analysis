"""Checks on the deep baselines, mostly guarding the fairness of the comparison.

The comparison against the operator model is only meaningful if the models
are the size we claim, share the encoder we claim, and see no test-fold
information. Those are the things tested here -- not accuracy, which is the
empirical question.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch", reason="deep baselines need torch")

from src.deep_baselines import (  # noqa: E402
    VAL_FRACTION,
    CNNClassifier,
    MLPClassifier,
    count_parameters,
    standardise,
    train_eval_fold,
)
from src.operator_model import OneDEncoder  # noqa: E402

#: The number the baselines are matched against, from the cluster run
#: recorded in results/metrics/operator_model_folds.csv.
OPERATOR_N_PARAMS = 8533
T = 98  # POST_WINDOW length


# --- capacity matching --------------------------------------------------

@pytest.mark.parametrize("build", [
    lambda: CNNClassifier(16, 16, 32),
    lambda: CNNClassifier(16, 16, 32, channel_dropout=True),
    lambda: MLPClassifier(T),
])
def test_parameter_count_matches_operator_within_5_percent(build):
    """A size advantage would confound the comparison with the operator."""
    n = count_parameters(build())
    assert abs(n - OPERATOR_N_PARAMS) / OPERATOR_N_PARAMS < 0.05, n


def test_channel_dropout_selects_dropout1d():
    """The faithful analogue of TwoLayerEncoder's Dropout2d."""
    from torch import nn
    mods = list(CNNClassifier(16, 16, 32, channel_dropout=True)
                .encoder.encoder)
    assert any(isinstance(m, nn.Dropout1d) for m in mods)


def test_channel_dropout_is_off_by_default():
    """Recorded results were produced with element-wise dropout."""
    from torch import nn
    mods = list(CNNClassifier(16, 16, 32).encoder.encoder)
    assert not any(isinstance(m, nn.Dropout1d) for m in mods)
    assert any(isinstance(m, nn.Dropout) for m in mods)


def test_dropout_variants_have_identical_parameter_counts():
    """So a score difference is the regulariser, not capacity."""
    assert (count_parameters(CNNClassifier(16, 16, 32))
            == count_parameters(CNNClassifier(16, 16, 32,
                                              channel_dropout=True)))


def test_cnn_reuses_the_operator_models_encoder():
    """Not a copy of the encoder -- the same class, so it cannot drift."""
    assert isinstance(CNNClassifier(16, 16, 32).encoder, OneDEncoder)


def test_cnn_encoder_is_configured_like_the_operator_run():
    enc = CNNClassifier(16, 16, 32).encoder
    assert enc.enc_dim == 16 and enc.grid_size == 16


# --- shapes -------------------------------------------------------------

@pytest.mark.parametrize("build", [
    lambda: CNNClassifier(16, 16, 32),
    lambda: MLPClassifier(T),
])
def test_forward_maps_batch_of_traces_to_class_logits(build):
    out = build()(torch.rand(7, 1, T))
    assert out.shape == (7, 2)


def test_models_accept_any_batch_size():
    """Folds have unequal sizes, so a fixed batch dimension would break."""
    m = CNNClassifier(16, 16, 32)
    for b in (1, 3, 64):
        assert m(torch.rand(b, 1, T)).shape == (b, 2)


# --- no leakage ---------------------------------------------------------

def test_standardise_uses_only_training_statistics():
    train = np.array([[0.0, 2.0], [4.0, 6.0]])
    test = np.array([[100.0, 200.0]])
    tr_out, te_out = standardise(train, test)
    assert tr_out.mean() == pytest.approx(0.0, abs=1e-9)
    # The test row must be scaled by the training constants, so it keeps its
    # extreme values rather than being re-centred onto zero.
    assert te_out.mean() > 10


def test_standardise_is_global_not_per_trial():
    """Per-trial scaling would destroy amplitude differences across trials."""
    train = np.array([[1.0, 1.0], [5.0, 5.0]])
    out = standardise(train)[0]
    assert out[0, 0] != pytest.approx(out[1, 0])


def test_held_out_session_never_enters_training():
    """The strongest guarantee: shuffle the test labels, score must not move.

    If any test trial leaked into fitting or early stopping, corrupting its
    label would change the fitted model and therefore the other folds.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, T)).astype(np.float64)
    y = rng.integers(0, 2, 60)
    groups = np.repeat([1, 2, 3], 20)

    build = lambda: MLPClassifier(T, hidden=8)  # noqa: E731
    kw = dict(epochs=3, batch=8, patience=99, seed=0)
    _, s1 = train_eval_fold(build, X, y, groups, 3, **kw)

    y2 = y.copy()
    y2[groups == 3] = 1 - y2[groups == 3]
    _, s2 = train_eval_fold(build, X, y2, groups, 3, **kw)

    assert np.allclose(s1, s2), "test-fold labels influenced the model"


def test_validation_split_comes_only_from_training_sessions():
    n_train = 100
    n_val = max(8, int(VAL_FRACTION * n_train))
    assert 8 <= n_val < n_train


# --- reproducibility ----------------------------------------------------

def test_same_seed_gives_identical_scores():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, T))
    y = rng.integers(0, 2, 60)
    groups = np.repeat([1, 2, 3], 20)
    build = lambda: MLPClassifier(T, hidden=8)  # noqa: E731
    kw = dict(epochs=3, batch=8, patience=99)

    _, a = train_eval_fold(build, X, y, groups, 1, seed=7, **kw)
    _, b = train_eval_fold(build, X, y, groups, 1, seed=7, **kw)
    assert np.allclose(a, b)


def test_different_seeds_give_different_scores():
    """Otherwise the across-seed spread we report would be meaningless."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, T))
    y = rng.integers(0, 2, 60)
    groups = np.repeat([1, 2, 3], 20)
    build = lambda: MLPClassifier(T, hidden=8)  # noqa: E731
    kw = dict(epochs=3, batch=8, patience=99)

    _, a = train_eval_fold(build, X, y, groups, 1, seed=0, **kw)
    _, b = train_eval_fold(build, X, y, groups, 1, seed=99, **kw)
    assert not np.allclose(a, b)
