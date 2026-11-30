"""Matched current/previous Action traces for the old-data experiment suite.

Full windows use all 200 available samples (-5 to approximately +4.97 s).
Previous traces are ordered within session; their temporal separation from
the current action cannot be verified without trial timestamps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Window, signal_matrix
from .features import summary_features

CURRENT_PRE = Window(-5.0, 0.0, "current_pre")
FULL = Window(-5.0, 5.0, "full")
TARGETS = ("is_right_wheel", "is_collected")
HISTORY_COLS = ("is_right_wheel", "is_win", "is_collected", "chose_preferred")


def build_signal_pairs(df: pd.DataFrame):
    """Return current-trial metadata and tuples of separate signal blocks.

    All comparisons use the same trials, excluding the first per session.
    Sorting uses original file positions, never DataFrame index labels.
    Reject broken next-choice links rather than silently pairing gaps.
    """
    act = (df.loc[df.event_type == "Action"]
           .sort_values(["session", "row_in_file"])
           .reset_index(drop=True))
    if act.duplicated(["session", "row_in_file"]).any():
        raise ValueError("Duplicate Action row positions")
    previous, current = [], []
    for _, group in act.groupby("session", sort=False):
        idx = group.index.to_numpy()
        previous.extend(idx[:-1])
        current.extend(idx[1:])
    previous, current = np.asarray(previous, dtype=int), np.asarray(current, dtype=int)
    if not len(current):
        raise ValueError("No consecutive Action pairs")
    if not np.all(act.iloc[previous].next_choice.to_numpy()
                  == act.iloc[current].choice.to_numpy()):
        raise ValueError("Previous next_choice does not match current choice")
    sig = signal_matrix(act)
    prev = sig[previous][:, FULL.indices()]
    full = sig[current][:, FULL.indices()]
    pre = sig[current][:, CURRENT_PRE.indices()]
    if not all(np.isfinite(x).all() for x in (prev, full, pre)):
        raise ValueError("Non-finite signal in requested Action windows")
    blocks = {
        "current_pre": (pre,),
        "previous_full": (prev,),
        "previous_full+current_full": (prev, full),
        "current_full": (full,),
        "previous_full+current_pre": (prev, pre),
    }
    meta = act.iloc[current].copy().reset_index(drop=True)
    meta["previous_row_in_file"] = act.iloc[previous].row_in_file.to_numpy()
    for column in HISTORY_COLS:
        meta[f"prev_{column}"] = act.iloc[previous][column].to_numpy(dtype=int)
    meta["stay_choice"] = (act.iloc[current].choice.to_numpy()
                           == act.iloc[previous].choice.to_numpy())
    meta["stay_wheel"] = (act.iloc[current].is_right_wheel.to_numpy()
                          == act.iloc[previous].is_right_wheel.to_numpy())
    return meta, blocks


def represent_blocks(blocks: tuple[np.ndarray, ...], representation: str):
    """Preserve the boundary between trials when computing curve features."""
    if representation == "raw":
        return np.hstack(blocks)
    if representation == "summary":
        return np.hstack([summary_features(block) for block in blocks])
    raise ValueError(f"Unsupported representation: {representation}")
