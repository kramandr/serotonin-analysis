"""Guard the matched baseline's isolation and inference aggregation."""
import json

import numpy as np
import torch

from scripts.run_winloss_baseline import KEYS, publish
from src.cnn_trial_signal import session_split
from src.deep_baselines import MLPClassifier, train_eval_fold


def test_session_validation_never_uses_test_labels():
    torch.set_num_threads(1)
    rng = np.random.default_rng(9)
    groups = np.repeat(['49', '58', '59', '60', '61'], 20)
    X = rng.normal(size=(100, 98))
    y = np.tile([0, 1], 50)
    fit, val, test = session_split(groups, '49')
    assert set(groups[fit]) == {'59', '60', '61'}
    assert set(groups[val]) == {'58'}
    assert not set(fit) & set(val) and not set(test) & set(fit)
    kwargs = dict(epochs=2, batch=8, seed=0, validation='session')
    build = lambda: MLPClassifier(98, hidden=4)
    _, a = train_eval_fold(build, X, y, groups, '49', **kwargs)
    changed = y.copy()
    changed[test] = 1-changed[test]
    _, b = train_eval_fold(build, X, changed, groups, '49', **kwargs)
    np.testing.assert_array_equal(a, b)


def test_complete_seed_session_family_required_for_pvalues(tmp_path):
    cache = tmp_path / 'cache'
    cache.mkdir()
    rows = [dict(model=k, seed=s, session=g, auc=.7)
            for k in KEYS for s in ([0, 1] if k.startswith(('cnn', 'mlp')) else [0])
            for g in ['49', '58']]
    (cache / 'observed.json').write_text(json.dumps(rows))
    # A nearly complete null must never count as a completed draw.
    (cache / 'label_0000.json').write_text(json.dumps(rows[:-1]))
    publish(tmp_path, [0, 1], np.array(['49', '58']), 1)
    status = json.loads((tmp_path / 'status.json').read_text())
    assert status['observed_complete']
    assert status['complete_permutations']['label'] == 0
    assert 'label_p' not in (tmp_path / 'summary.csv').read_text()
    for r in rows:
        r['auc'] = .5
    (cache / 'label_0000.json').write_text(json.dumps(rows))
    publish(tmp_path, [0, 1], np.array(['49', '58']), 1)
    import pandas as pd
    summary = pd.read_csv(tmp_path / 'summary.csv')
    assert np.all(summary.label_p_fwer7 == .5)


def test_parallel_draw_resumes_without_repeating_fits(tmp_path, monkeypatch):
    from scripts import run_winloss_nulls as runner
    from src.decoding import make_models, represent
    groups = np.repeat(['49', '58', '59', '60', '61'], 8)
    X = np.random.default_rng(0).normal(size=(40, 98))
    y = np.tile([0, 1], 20)
    (tmp_path/'cache').mkdir()
    models = make_models()
    runner.STATE.update(out=tmp_path, X=X, y=y, groups=groups, models=models,
                        Z={k: represent(X, rep) for k, (_, rep) in models.items()})
    class DummyEstimator:
        def fit(self, X, y):
            return self
        def predict_proba(self, X):
            return np.tile([.5, .5], (len(X), 1))
    monkeypatch.setattr(runner, 'clone', lambda _: DummyEstimator())
    calls = []
    def fake_fold(build, X, labels, groups, session, **kwargs):
        calls.append((session, kwargs['seed'], kwargs['validation']))
        return .5, np.full((groups == session).sum(), .5)
    monkeypatch.setattr(runner, 'train_eval_fold', fake_fold)
    runner.execute(('label', 0))
    assert len(calls) == 100
    rows = json.loads((tmp_path/'cache/label_0000.json').read_text())
    assert len(rows) == 115
    runner.execute(('label', 0))
    assert len(calls) == 100
