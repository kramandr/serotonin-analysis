"""Leakage, temporal-block boundaries, randomisation and resume guards."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")
from src.cnn_trial_signal import TrainingConfig, TrialCNN, fit_fold, session_split, standardise_blocks
from src.trial_inference import history_strata, permutation_index, permutation_p
from scripts.run_cnn_trial_signal import atomic_json, job_stats, run_job


def toy():
    groups = np.repeat(["a", "b", "c", "d", "e"], 12)
    y = np.tile([0, 1], 30)
    rng = np.random.default_rng(4)
    return (rng.normal(size=(60, 100)), rng.normal(size=(60, 200))), np.zeros((60, 4)), y, groups


def test_whole_sessions_disjoint_and_normalisation_fit_only():
    blocks, _, _, groups = toy()
    for session in np.unique(groups):
        fit, val, test = session_split(groups, session)
        assert not set(groups[fit]) & set(groups[val])
        assert not set(groups[test]) & set(groups[val])
        assert not set(groups[fit]) & set(groups[test])
        assert len(fit) + len(val) + len(test) == len(groups)
        changed = blocks[0].copy()
        changed[np.r_[val, test]] += 10000
        a = standardise_blocks((blocks[0],), fit)[0]
        b = standardise_blocks((changed,), fit)[0]
        np.testing.assert_array_equal(a[fit], b[fit])


def test_blocks_encoded_separately_and_order_preserved():
    model = TrialCNN(2, 4).eval()
    shapes = []
    handle = model.encoder.register_forward_pre_hook(lambda m, inputs: shapes.append(inputs[0].shape[-1]))
    out = model([torch.zeros(3, 1, 100), torch.zeros(3, 1, 200)], torch.zeros(3, 4))
    handle.remove()
    assert out.shape == (3, 2)
    assert shapes == [100, 200]  # Never a 300-sample artificial continuous trace.


def test_conditional_randomisation_preserves_history_target_tables():
    _, history, y, groups = toy()
    history[:, 0] = np.tile([0, 0, 1, 1], 15)
    strata = history_strata(groups, history)
    idx = permutation_index(groups, history, "conditional", 5, 0)
    assert not np.array_equal(idx, np.arange(len(y)))
    np.testing.assert_array_equal(strata[idx], strata)
    for s in np.unique(strata):
        assert y[idx][strata == s].sum() == y[strata == s].sum()
    np.testing.assert_array_equal(idx, permutation_index(groups, history, "conditional", 5, 0))


def test_circular_shift_stays_in_session_and_preserves_order_modulo_wrap():
    _, h, _, groups = toy()
    idx = permutation_index(groups, h, "circular", 5, 4)
    np.testing.assert_array_equal(groups[idx], groups)
    for s in np.unique(groups):
        pos = np.flatnonzero(groups == s)
        assert np.all(np.diff(idx[pos]) % len(pos) == 1)


def test_maxstat_uses_shared_complete_draws_and_plus_one():
    p, pf = permutation_p([.7, .6], [[.5, .7], [.6, .5]])
    np.testing.assert_allclose(p, [1/3, 2/3])
    np.testing.assert_allclose(pf, [2/3, 1])


def test_training_determinism_and_test_labels_do_not_change_predictions():
    torch.set_num_threads(1)
    blocks, h, y, groups = toy()
    config = TrainingConfig(epochs=2)
    a = fit_fold(blocks, h, y, groups, "a", 7, config)
    changed = y.copy()
    changed[groups == "a"] = 1 - changed[groups == "a"]
    b = fit_fold(blocks, h, changed, groups, "a", 7, config)
    np.testing.assert_array_equal(a["scores"], b["scores"])
    assert a["auc"] == pytest.approx(1 - b["auc"])
    assert a["validation_session"] == "b"


def test_partial_cache_not_reported_as_complete_and_duplicate_rejected(tmp_path):
    path = tmp_path / "job.json"
    specs = [("behaviour_only", "none", True)]
    row = dict(model="behaviour_only", target="is_right_wheel", seed=0, session="a", auc=.5)
    atomic_json(path, [row])
    assert job_stats(path, specs, [0], ["a", "b"]) is None
    atomic_json(path, [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        job_stats(path, specs, [0], ["a", "b"])


def test_resume_skips_completed_fits(tmp_path, monkeypatch):
    blocks, h, y, groups = toy()
    specs = [("behaviour_only", "none", True)]
    path = tmp_path / "job.json"
    config = TrainingConfig(epochs=1)
    assert run_job(path, specs, {"x": blocks}, h, {"is_right_wheel": y}, groups,
                   [0], config, float("inf"), observed=True)
    monkeypatch.setattr("scripts.run_cnn_trial_signal.fit_fold", lambda *a, **k: pytest.fail("Refitted cached fold"))
    assert run_job(path, specs, {"x": blocks}, h, {"is_right_wheel": y}, groups,
                   [0], config, float("inf"), observed=True)
