import numpy as np
import pandas as pd
import pytest
from src.pharmacology_preference import prepare


def events():
    rows = []
    for mouse in ['a', 'b', 'c', 'd', 'e']:
        for i, choice in enumerate(['LeftW_LeftR', 'RightW_RightR', 'LeftW_LeftR', 'LeftW_RightR']):
            rows.append(dict(recording=mouse, mouse=mouse, row_in_file=2*i,
                event_type='Action', choice=choice, preferred_option='LeftW_LeftR',
                best_option='RightW_RightR', next_choice='terminal', outcome='Loss',
                signal=np.arange(200, dtype=float) + 1000*i))
        rows.append(dict(rows[-1], row_in_file=9, event_type='Collection'))
    return pd.DataFrame(rows)


def test_same_trial_preference_keeps_first_last_actions_and_ignores_other_annotations():
    frame = events()
    d = prepare(frame)
    np.testing.assert_array_equal(d['y'], np.tile([1, 0, 1, 0], 5))
    assert len(d['ids']) == 20
    assert d['ids'][0] == 'a:0' and d['ids'][3] == 'a:6'
    for feature, start, stop in [('current_pre', 0, 98), ('current_post', 100, 198), ('current_full', 0, 200)]:
        np.testing.assert_array_equal(d['blocks'][feature][0][3], np.arange(start, stop) + 3000)
    frame['best_option'] = 'LeftW_LeftR'
    frame['outcome'] = 'Win'
    frame['next_choice'] = 'LeftW_LeftR'
    np.testing.assert_array_equal(prepare(frame)['y'], d['y'])


@pytest.mark.parametrize('field,value', [('preferred_option', None), ('choice', 'unknown')])
def test_ambiguous_labels_raise_instead_of_becoming_negative(field, value):
    frame = events()
    frame.loc[0, field] = value
    with pytest.raises(ValueError):
        prepare(frame)


def test_changing_preference_and_duplicate_ids_are_rejected():
    frame = events()
    frame.loc[0, 'preferred_option'] = 'RightW_RightR'
    with pytest.raises(ValueError, match='changes'):
        prepare(frame)
    frame = events()
    with pytest.raises(ValueError, match='Duplicate'):
        prepare(pd.concat([frame, frame.iloc[[0]]]))


def test_single_class_mouse_is_rejected():
    frame = events()
    frame.loc[frame.mouse.eq('a'), 'choice'] = 'LeftW_LeftR'
    with pytest.raises(ValueError, match='both preference classes'):
        prepare(frame)


def test_supplied_right_wheel_spelling_is_retained_for_exact_matching():
    frame = events()
    frame.loc[frame.mouse.eq('a'), 'preferred_option'] = 'RightW_RightW'
    frame.loc[0, 'choice'] = 'RightW_RightW'
    d = prepare(frame)
    np.testing.assert_array_equal(d['y'][:4], [1, 0, 0, 0])


def test_fleet_training_resume_and_verified_publication(tmp_path, monkeypatch):
    import torch
    import scripts.run_pharmacology_preference as runner
    from src.cnn_trial_signal import TrainingConfig
    torch.set_num_threads(1)
    frame = pd.concat([events().assign(row_in_file=lambda f: f.row_in_file + 20*i)
                       for i in range(3)], ignore_index=True)
    d = prepare(frame)
    rng = np.random.default_rng(7)
    d['blocks']['current_full'] = (rng.normal(size=(len(d['y']), 200)),)
    key = ('saline', 'DLS', '470')
    monkeypatch.setattr(runner, 'OUT', tmp_path)
    monkeypatch.setitem(runner.STATE, 'data', {key: d})
    monkeypatch.setattr(runner, 'TrainingConfig', lambda: TrainingConfig(epochs=1))
    (tmp_path / 'cache').mkdir()
    jobs = [key + ('current_full', model) for model in runner.MODELS]
    for job in jobs:
        runner.execute(job)
        path = tmp_path / 'cache' / (runner.job_key(job) + '.json')
        saved = path.read_bytes()
        runner.execute(job)
        assert path.read_bytes() == saved
    runner.publish({key: d}, jobs)
    summary = pd.read_csv(tmp_path / 'summary.csv')
    assert len(summary) == 5
    folds = pd.read_csv(tmp_path / 'folds.csv')
    assert len(folds) == 65
    np.testing.assert_allclose(folds.baseline_auc, .5)
    assert (tmp_path / 'REPORT.md').exists()
    assert (tmp_path / 'comparison.png').exists()
