import numpy as np
import pandas as pd

from src.collection_windows import (BIN_FEATURES, WINDOWS, prepare, window_table,
                                    mouse_trace_means)
from src.collection_preference import prepare as original_prepare


def events():
    rng = np.random.default_rng(12)
    rows = []
    for mouse in ['a', 'b', 'c', 'd', 'e']:
        for i in range(16):
            row = dict(recording=mouse, mouse=mouse, row_in_file=2*i,
                event_type='Action', choice='LeftW_LeftR' if i % 2 else 'RightW_RightR',
                preferred_option='LeftW_LeftR', best_option='RightW_RightR',
                outcome='Loss' if i % 4 == 0 else 'Win', collected='Collected',
                next_choice='not_a_predictor', signal=np.zeros(200))
            rows.append(row)
            rows.append(dict(row, event_type='Collection', row_in_file=2*i+1,
                             signal=rng.normal(size=500)))
    return pd.DataFrame(rows)


def test_bins_partition_every_sample_once_and_keep_both_paper_windows():
    coverage = np.zeros(500, int)
    for name in BIN_FEATURES:
        coverage[WINDOWS[name]] += 1
    np.testing.assert_array_equal(coverage, 1)
    assert WINDOWS['full_25s'] == slice(0, 500)
    assert WINDOWS['manuscript_m1_4'] == slice(80, 180)
    assert WINDOWS['bin_0_5'] == slice(100, 200)
    assert window_table().n_samples.tolist() == [500, 100, 100, 100, 100, 100, 100]


def test_full_trace_keeps_late_samples_and_identical_cohorts_without_mutation():
    frame = events()
    frame.at[1, 'signal'] = np.arange(500.)
    old = original_prepare(frame)
    new = prepare(frame)
    for co in new:
        for field in ['ids', 'g', 'y']:
            np.testing.assert_array_equal(old[co][field], new[co][field])
    d = new['all_collections']
    np.testing.assert_array_equal(d['blocks']['full_25s'][0][0], np.arange(500.))
    np.testing.assert_array_equal(d['blocks']['bin_15_20'][0][0], np.arange(400., 500.))
    assert old['all_collections']['blocks']['current_full'][0].shape[1] == 200
    np.testing.assert_array_equal(frame.loc[1, 'signal'], np.arange(500.))


def test_trace_summaries_are_per_mouse_and_baseline_display_does_not_change_input():
    frame = pd.DataFrame([
        dict(mouse=m, choice='p' if label else 'n', preferred_option='p',
             signal=np.arange(500.) + offset)
        for m, label, offset in [('a', 1, 10), ('a', 1, 20), ('a', 0, 0),
                                 ('b', 1, 100), ('b', 0, 0)]])
    saved = np.stack(frame.signal).copy()
    native = mouse_trace_means(frame)
    assert native['a'][1]['n'] == 2
    np.testing.assert_array_equal(native['a'][1]['mean'], np.arange(500.)+15)
    # Equal-mouse and pooled-trial summaries differ for this intentionally unequal cohort.
    assert np.mean([v[1]['mean'][0] for v in native.values()]) == 57.5
    relative = mouse_trace_means(frame, baseline_relative=True)
    for v in relative.values():
        np.testing.assert_allclose(v[1]['mean']-v[0]['mean'], 0)
    np.testing.assert_array_equal(np.stack(frame.signal), saved)


def test_full_500_and_short_100_sample_training_resume_and_publication(tmp_path, monkeypatch):
    import torch
    import scripts.run_collection_windows as runner
    from src.cnn_trial_signal import TrainingConfig
    torch.set_num_threads(1)
    d = prepare(events())['rewarded']
    key = ('saline', 'DLS', '470', 'rewarded')
    monkeypatch.setattr(runner, 'OUT', tmp_path)
    monkeypatch.setitem(runner.STATE, 'data', {key: d})
    monkeypatch.setattr(runner, 'TrainingConfig', lambda: TrainingConfig(epochs=1))
    (tmp_path/'cache').mkdir()
    jobs = [key+(feature, model) for feature in ['full_25s', 'manuscript_m1_4']
            for model in runner.MODELS]
    for job in jobs:
        runner.execute(job)
        path = tmp_path/'cache'/(runner.job_key(job)+'.json')
        saved = path.read_bytes()
        runner.execute(job)
        assert path.read_bytes() == saved
    runner.publish({key: d}, jobs)
    assert len(pd.read_csv(tmp_path/'folds.csv')) == 130
    assert len(pd.read_csv(tmp_path/'summary.csv')) == 10
    assert (tmp_path/'REPORT.md').exists()
