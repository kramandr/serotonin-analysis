"""Loading and windowing for the DLS GRAB-5HT3.5 dataset.

Files: ``<session>-1_Channel_1_Event_470.csv``. 470 nm channel with a
double-exponential bleaching fit already subtracted by the source lab.

Format
------
Row 0 is a sparse annotation row (time anchors), not data. Rows 1+ are
events: columns 0-6 are labels (see LABEL_COLUMNS), 7-506 are 500 signal
samples.

Time base: the row-0 anchors are not perfectly evenly spaced, so the window
is treated as a uniform -5 .. +20 s grid over 500 samples (fs ~= 19.96 Hz).
Every anchor then lands within one sample of nominal.

Gotchas
-------
* Every 'Action' row is valid only for samples 0..199 (-5 to +4.97 s) and is
  NaN beyond that; 'Collection' rows are complete. Verified across all 408
  Action rows. ``get_xy`` raises if a window extends past the truncation.
* Choice label 'RightW_RightW' breaks the ``<wheel>W_<side>R`` pattern and is
  probably a typo for 'RightW_RightR'. It is NOT rewritten here; derived
  columns use only the first token, which is unambiguous.
* One trial = one 'Action' row, plus a 'Collection' row only if collected.
  n = 408 trials, not 655 rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Constants derived empirically from the raw files
# --------------------------------------------------------------------------

N_SAMPLES = 500
T_START, T_END = -5.0, 20.0
DT = (T_END - T_START) / (N_SAMPLES - 1)          # 0.0501 s
FS = 1.0 / DT                                     # ~19.96 Hz
TIME = np.linspace(T_START, T_END, N_SAMPLES)

#: Last valid sample index for 'Action'-aligned rows (inclusive).
ACTION_LAST_VALID_IDX = 199

LABEL_COLUMNS = [
    "best_option",
    "preferred_option",
    "event_type",
    "choice",
    "outcome",
    "collected",
    "next_choice",
]

SIGNAL_PREFIX = "s"
SIGNAL_COLUMNS = [f"{SIGNAL_PREFIX}{i}" for i in range(N_SAMPLES)]


@dataclass(frozen=True)
class Window:
    """A time window in seconds, inclusive of both endpoints."""

    start: float
    stop: float
    name: str

    def indices(self) -> np.ndarray:
        mask = (TIME >= self.start) & (TIME <= self.stop)
        return np.flatnonzero(mask)


#: Post-event window. The scientific window of interest.
POST_WINDOW = Window(0.0, 4.9, "post")

#: Pre-event control window. Used as a negative control: for an effect that
#: is genuinely time-locked to the event, decoding here should be at chance.
PRE_WINDOW = Window(-5.0, -0.1, "pre")

#: The transient itself. Part J measured the reward response rising after
#: the action, peaking at +0.5-1.0 s and back to baseline by ~1 s; 1.5 s
#: covers it with margin. Used to test whether the integral operator's
#: weakness is that it averages over a window mostly containing nothing.
EARLY_WINDOW = Window(0.0, 1.5, "early")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def _session_id(path: Path) -> str:
    m = re.match(r"(\d+)-", path.name)
    if m is None:
        raise ValueError(f"Cannot parse session id from filename: {path.name}")
    return m.group(1)


def load_session(path: str | Path) -> pd.DataFrame:
    """Load one session CSV into a tidy DataFrame.

    Returns one row per recorded event (Action or Collection), with the
    label columns, a ``session`` column, and 500 signal columns s0..s499.
    Signal values are floats; NaN is preserved, never imputed here.
    """
    path = Path(path)
    raw = pd.read_csv(path, header=None, skiprows=1, low_memory=False)

    if raw.shape[1] != len(LABEL_COLUMNS) + N_SAMPLES:
        raise ValueError(
            f"{path.name}: expected {len(LABEL_COLUMNS) + N_SAMPLES} columns, "
            f"got {raw.shape[1]}"
        )

    meta = raw.iloc[:, : len(LABEL_COLUMNS)].copy()
    meta.columns = LABEL_COLUMNS
    meta = meta.apply(lambda c: c.str.strip() if c.dtype == object else c)

    sig = raw.iloc[:, len(LABEL_COLUMNS) :].astype(float)
    sig.columns = SIGNAL_COLUMNS

    meta["session"] = _session_id(path)
    meta["row_in_file"] = np.arange(len(meta))

    return pd.concat([meta.reset_index(drop=True), sig.reset_index(drop=True)], axis=1)


def load_all(data_dir: str | Path) -> pd.DataFrame:
    """Load every ``*Channel_1_Event_470.csv`` in ``data_dir``."""
    data_dir = Path(data_dir)
    paths = sorted(data_dir.glob("*Channel_1_Event_470.csv"))
    if not paths:
        raise FileNotFoundError(f"No matching CSVs in {data_dir}")
    df = pd.concat([load_session(p) for p in paths], ignore_index=True)
    return add_derived_labels(df)


# --------------------------------------------------------------------------
# Derived labels
# --------------------------------------------------------------------------

def add_derived_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary label columns used as decoding targets.

    All derivations are mechanical restatements of the raw labels. Nothing
    here encodes an assumption about task design beyond the column names
    supplied by Yann.
    """
    out = df.copy()

    # Wheel actually turned. First token of the choice label; unambiguous
    # even given the RightW_RightW anomaly.
    out["wheel"] = out["choice"].str.split("_").str[0]          # LeftW | RightW

    # Did the animal pick the option flagged as 'best' for this session?
    out["chose_preferred"] = out["choice"] == out["best_option"]

    out["is_win"] = out["outcome"] == "Win"
    out["is_collected"] = out["collected"] == "Collected"
    out["is_right_wheel"] = out["wheel"] == "RightW"

    return out


#: Decoding targets: column name -> human-readable description.
TARGETS = {
    "is_win": "Win vs Loss",
    "is_collected": "Reward collected vs not",
    "chose_preferred": "Chose session's preferred option vs not",
    "is_right_wheel": "Right vs Left wheel",
}


# --------------------------------------------------------------------------
# Matrix extraction
# --------------------------------------------------------------------------

def signal_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return the (n_rows, 500) signal array."""
    return df[SIGNAL_COLUMNS].to_numpy(dtype=float)


def get_xy(
    df: pd.DataFrame,
    target: str,
    window: Window,
    event_type: str = "Action",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (X, y, groups) for a decoding problem.

    Parameters
    ----------
    df : tidy frame from :func:`load_all`
    target : one of :data:`TARGETS`
    window : time window to slice
    event_type : 'Action' or 'Collection'

    Returns
    -------
    X : (n_trials, n_timepoints) float array, no NaNs
    y : (n_trials,) int array of 0/1
    groups : (n_trials,) session ids, for grouped cross-validation
    """
    if target not in TARGETS:
        raise ValueError(f"Unknown target {target!r}; expected one of {list(TARGETS)}")

    sub = df[df["event_type"] == event_type]
    idx = window.indices()

    if event_type == "Action" and idx.max() > ACTION_LAST_VALID_IDX:
        raise ValueError(
            f"Window {window.name} ({window.start}..{window.stop}s) extends past "
            f"the Action-row truncation at sample {ACTION_LAST_VALID_IDX} "
            f"({TIME[ACTION_LAST_VALID_IDX]:.2f}s). Choose a shorter window."
        )

    X = signal_matrix(sub)[:, idx]
    y = sub[target].to_numpy().astype(int)
    groups = sub["session"].to_numpy()

    if np.isnan(X).any():
        raise ValueError(
            "NaNs present in extracted window; this indicates the truncation "
            "assumption is violated for this file."
        )

    return X, y, groups
