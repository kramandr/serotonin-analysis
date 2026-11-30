"""1D adaptation of the integral-operator model for photometry traces.

The operator itself lives in `source/`, vendored from the autism/MRI
project (see `source/__init__.py`). Only the pieces that differ for a 1D
time-domain problem are defined here.

What changes relative to the 2D MRI notebooks
---------------------------------------------
The MRI pipeline treats an image as a function on a 2D spatial domain: a
Conv2d encoder produces `enc_dim + 2` channels on an H x W grid, the last
two channels are read off one corner as a per-sample conditioning vector,
and `integral_operator(dim=2, ...)` integrates over that 2D domain.

A photometry trial is a function on a **1D time domain**, so:

  dim              2  ->  1
  encoder          Conv2d  ->  Conv1d (`OneDEncoder` below)
  reserved channels    +2  ->  +1
  G_global coord_dim    2  ->  1
  grid             H x W  ->  T'

`ThreeDEncoder` in `source/models.py` does the same thing in the other
direction (+3 for dim=3), so this follows an established convention.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

#: Repository root -- `source/` lives directly under it, and the package
#: imports itself as `source.*`, so the root is what has to be importable.
REPO_ROOT = Path(__file__).resolve().parents[1]


def ensure_source_importable() -> Path:
    """Make `import source.integral_operator` work from anywhere.

    `source/` is vendored into this repository, so this only has to put the
    repo root on sys.path -- no external checkout to locate.
    """
    if not (REPO_ROOT / "source" / "integral_operator.py").exists():
        raise FileNotFoundError(
            f"{REPO_ROOT / 'source'} is missing or incomplete. It is vendored "
            "from the autism/MRI project; re-copy that project's source/ "
            "directory here (minus utils.py and voxel_utils.py)."
        )
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return REPO_ROOT


class OneDEncoder(nn.Module):
    """Conv1d counterpart of `TwoLayerEncoder`, for (B, 1, T) traces.

    Outputs `enc_dim + 1` channels: `enc_dim` feature channels plus one
    reserved channel read off the last position as the conditioning
    coordinate, mirroring the +2 / +3 convention of the 2D and 3D encoders.

    `grid_size` forces a fixed output length with an adaptive pool, so the
    operator's internal grid does not have to be re-derived whenever the
    input window changes length.

    Known fidelity gap: `channel_dropout`
    -------------------------------------
    `TwoLayerEncoder` uses `nn.Dropout2d`, which drops whole *channels*.
    The faithful 1D analogue is `nn.Dropout1d`, but this class shipped with
    plain `nn.Dropout` (independent elements), and every result recorded in
    `results/metrics/` was produced with it. The default therefore stays
    `False` so those numbers stay reproducible; pass `channel_dropout=True`
    for the faithful version. It affects the operator model and the CNN
    baseline identically, so it cannot explain the gap between them -- it
    is on the list of things to test, not a suspected cause.
    """

    def __init__(self, in_dim: int = 1, enc_dim: int = 16, grid_size: int = 16,
                 hidden_dim: int = 32, dropout: float = 0.0,
                 channel_dropout: bool = False):
        super().__init__()
        self.grid_size = grid_size
        self.enc_dim = enc_dim
        drop = nn.Dropout1d if channel_dropout else nn.Dropout
        self.encoder = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            drop(dropout),
            nn.Conv1d(hidden_dim, enc_dim + 1, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(enc_dim + 1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(grid_size),
        )

    def forward(self, x):
        return self.encoder(x)


def split_encoding(encoded: torch.Tensor):
    """Split encoder output into the function values and the coordinate.

    Mirrors the MRI training loop's
    ``inputs, x = encoded[...,:-2], encoded[:,-1,-1,-2:]``.

    Parameters
    ----------
    encoded : (B, enc_dim+1, T') straight from :class:`OneDEncoder`

    Returns
    -------
    y : (B, T', enc_dim)  function samples on the time grid
    x : (B, 1)            per-trial conditioning coordinate
    """
    e = encoded.permute(0, 2, 1)          # (B, T', enc_dim+1)
    return e[..., :-1], e[:, -1, -1:]


def make_time_grid(grid_size: int, batch_size: int, device) -> torch.Tensor:
    """(B, T', 1) grid on [0, 1] -- the 1D analogue of `space_grid`."""
    t = torch.linspace(0, 1, grid_size)
    return t.view(1, grid_size, 1).repeat(batch_size, 1, 1).to(device)


def count_parameters(*modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def describe_device() -> str:
    """Report the device and warn loudly if this will run on CPU.

    Monte-Carlo integration with RBF interpolation is heavy; a full
    leave-one-session-out run is a GPU job.
    """
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"device: cuda:0  ({name})")
        return "cuda:0"
    print("device: cpu")
    print("  WARNING: no GPU visible. The operator model Monte-Carlo "
          "integrates on every\n           forward pass -- a full 5-fold run "
          "on CPU is impractical. Use a GPU node,\n           or drop "
          "MC_SAMPLINGS and EPOCHS sharply for a smoke test.")
    return "cpu"
