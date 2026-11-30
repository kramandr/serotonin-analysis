"""Frozen full-Collection and five-second temporal localization inputs."""
import numpy as np
import pandas as pd

from .data import TIME
from .collection_preference import COHORTS, prepare as prepare_collections

# Half-open windows, except the final endpoint includes the last supplied sample.
BOUNDS = {
    'full_25s': (-5., 20.),
    'bin_m5_0': (-5., 0.),
    'bin_0_5': (0., 5.),
    'bin_5_10': (5., 10.),
    'bin_10_15': (10., 15.),
    'bin_15_20': (15., 20.),
    'manuscript_m1_4': (-1., 4.),
}
FEATURES = list(BOUNDS)
BIN_FEATURES = FEATURES[1:6]
WINDOWS = {}
for name, (start, stop) in BOUNDS.items():
    indices = np.flatnonzero((TIME >= start) & ((TIME <= stop) if stop == 20 else (TIME < stop)))
    WINDOWS[name] = slice(int(indices[0]), int(indices[-1]) + 1)


def window_table():
    return pd.DataFrame([
        dict(feature=name, nominal_start_s=BOUNDS[name][0], nominal_stop_s=BOUNDS[name][1],
             start_index=window.start, stop_index_exclusive=window.stop,
             n_samples=window.stop-window.start, first_sample_s=TIME[window.start],
             last_sample_s=TIME[window.stop-1],
             kind='full' if name == 'full_25s' else 'localization' if name in BIN_FEATURES else 'manuscript')
        for name, window in WINDOWS.items()])


def prepare(events):
    data = prepare_collections(events)
    for d in data.values():
        x = np.stack(d['trials'].signal)
        d['blocks'] = {name: (x[:, window],) for name, window in WINDOWS.items()}
        np.testing.assert_array_equal(d['blocks']['full_25s'][0], x)
    return data


def mouse_trace_means(trials, baseline_relative=False):
    """Per-mouse class means; baseline is each trial's mean over [-5,-2.5)."""
    x = np.stack(trials.signal).astype(float)
    if baseline_relative:
        baseline = (TIME >= -5) & (TIME < -2.5)
        x = x - x[:, baseline].mean(axis=1, keepdims=True)
    y = trials.choice.eq(trials.preferred_option).to_numpy()
    groups = trials.mouse.to_numpy()
    result = {}
    for mouse in sorted(np.unique(groups)):
        result[mouse] = {}
        for label in [0, 1]:
            keep = (groups == mouse) & (y == label)
            if not keep.any():
                raise ValueError('Both labels required for mouse trace means')
            result[mouse][label] = dict(n=int(keep.sum()), mean=x[keep].mean(axis=0))
    return result
