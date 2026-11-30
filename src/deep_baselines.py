"""Conventional deep-learning baselines for the win/loss decoding task.

Why these exist
---------------
`notebooks/03` runs the integral-operator model. On its own, its score is
uninterpretable: a mean AUROC of, say, 0.57 could mean "operator learning
found something modest" or "any small network on 408 traces gets 0.57".
Nothing distinguishes those without a conventional network trained under
the *same* protocol.

Two baselines, chosen so that each isolates one thing:

``CNNClassifier``
    The **same** `OneDEncoder` as the operator model, with the integral
    operator replaced by a linear head. Encoder, normalisation, folds,
    optimiser and early stopping are identical, so a difference between
    this and the operator model is attributable to the operator itself
    and not to "it is a neural network".

``MLPClassifier``
    The raw 98-sample trace straight into a dense layer -- no convolution,
    no notion that neighbouring samples are adjacent in time. Tests
    whether temporal structure is being exploited at all, or whether the
    decodable information survives treating the trace as an unordered
    bag of 98 numbers.

``OperatorClassifier`` wraps the encoder + integral operator in the same
``(B, 1, T) -> (B, 2)`` interface, so all three can be run through one
training function. That matters for the comparison: the harness is shared
code rather than three loops that have drifted apart.

Parameter counts are matched to the operator model (8533) via the head
width, so no model is handed a capacity advantage.

The training loop mirrors `notebooks/03` exactly -- same 15% early-stopping
split from the training sessions only, same Adam settings, same gradient
clipping, same best-validation-loss checkpoint. It is duplicated rather
than imported by that notebook because notebook 03 has already been run on
the cluster and its results are recorded; re-running it to share code
would cost GPU time for no scientific gain.

Cost: the CNN and MLP have no Monte-Carlo integration, so a full 5-fold,
5-seed run is minutes on a laptop CPU. Only the operator model needs a GPU.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from src.operator_model import OneDEncoder, split_encoding

#: Fraction of the training sessions held out for early stopping only.
#: It never selects across folds and never touches the test session.
VAL_FRACTION = 0.15


# --------------------------------------------------------------------------
# Models. All three take (B, 1, T) and return logits (B, n_classes).
# --------------------------------------------------------------------------

class CNNClassifier(nn.Module):
    """`OneDEncoder` + linear head -- the operator model's direct ablation.

    `head_hidden=20` puts the parameter count within ~1% of the operator
    model's 8533, so the two differ in *what the head does*, not in size.

    `channel_dropout` selects `nn.Dropout1d` (whole channels) over
    `nn.Dropout` (independent elements) inside the encoder -- see the note
    on `OneDEncoder`. It changes no parameter counts, so the two settings
    are directly comparable.
    """

    def __init__(self, enc_dim: int = 16, grid_size: int = 16,
                 hidden_dim: int = 32, head_hidden: int = 20,
                 dropout: float = 0.3, n_classes: int = 2,
                 channel_dropout: bool = False):
        super().__init__()
        self.encoder = OneDEncoder(1, enc_dim, grid_size=grid_size,
                                   hidden_dim=hidden_dim, dropout=dropout,
                                   channel_dropout=channel_dropout)
        # The encoder emits enc_dim + 1 channels; the operator model peels
        # the last one off as a coordinate. Here every channel is a feature,
        # so the head sees the whole (enc_dim + 1) x grid_size map.
        flat = (enc_dim + 1) * grid_size
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(flat, head_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(head_hidden, n_classes),
        )

    def forward(self, x):
        return self.head(self.encoder(x))


class MLPClassifier(nn.Module):
    """Dense network on the raw trace -- no temporal structure assumed."""

    def __init__(self, n_timepoints: int, hidden: int = 84,
                 dropout: float = 0.3, n_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_timepoints, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class OperatorClassifier(nn.Module):
    """Encoder + integral operator behind the same interface as the others.

    Lets the operator model be run through the shared harness -- in
    particular over several seeds, which `notebooks/03` does not do.
    Requires `source/` (see `src.operator_model.ensure_source_importable`).
    """

    def __init__(self, enc_dim: int = 16, grid_size: int = 16,
                 hidden_dim: int = 32, dropout: float = 0.3,
                 n_classes: int = 2, g_shapes=(64, 64),
                 mc_samplings: int = 300, batch_size: int = 32,
                 device="cpu"):
        super().__init__()
        from src.operator_model import ensure_source_importable, make_time_grid

        ensure_source_importable()
        from source.integral_operator import integral_operator
        from source.integrators import MonteCarlo
        from source.models import G_global

        self.encoder = OneDEncoder(1, enc_dim, grid_size=grid_size,
                                   hidden_dim=hidden_dim, dropout=dropout)
        self.operator = integral_operator(
            1, make_time_grid(grid_size, batch_size, device),
            G_global(enc_dim + 1, n_classes, list(g_shapes), coord_dim=1),
            MonteCarlo(), num_internal_points=grid_size,
            mc_samplings=mc_samplings,
        )

    def forward(self, x):
        y, coord = split_encoding(self.encoder(x))
        return self.operator(y, coord)


# --------------------------------------------------------------------------
# Shared training harness
# --------------------------------------------------------------------------

def standardise(train_X, *others):
    """Standardise by training-fold mean/std only (no test-fold leakage).

    A single global mean/std rather than per-trial, so relative amplitude
    across trials is preserved -- the same information the gradient
    boosting baseline saw.
    """
    mu, sd = train_X.mean(), train_X.std()
    return tuple((a - mu) / (sd + 1e-12) for a in (train_X,) + others)


def train_eval_fold(build, X, y, groups, held_out, *, device="cpu",
                    epochs: int = 60, batch: int = 32, lr: float = 1e-3,
                    weight_decay: float = 1e-2, patience: int = 15,
                    seed: int = 42, verbose: bool = False,
                    validation: str = "trial"):
    """Train on all sessions but `held_out`, return test AUROC.

    `build` is a zero-argument callable returning a fresh model; it is
    called after the seed is set, so model init is reproducible.

    Mirrors the loop in `notebooks/03`: 15% of the training trials are held
    out for early stopping, the checkpoint with the best validation loss is
    restored before scoring, and the test session is touched exactly once.
    ``validation='session'`` instead holds out the next sorted session
    cyclically for early stopping; all other training settings are unchanged.
    """
    te = groups == held_out
    tr_idx = np.flatnonzero(~te)

    # Validation split is seeded independently of the model seed, so that
    # across-seed variation reflects initialisation and batch order rather
    # than which trials happened to land in the early-stopping set.
    rng = np.random.default_rng(0)
    rng.shuffle(tr_idx)
    n_val = max(8, int(VAL_FRACTION * len(tr_idx)))
    if validation == "trial":
        val_idx, fit_idx = tr_idx[:n_val], tr_idx[n_val:]
    elif validation == "session":
        from src.cnn_trial_signal import session_split
        fit_idx, val_idx, _ = session_split(groups, held_out)
    else:
        raise ValueError("validation must be trial or session")

    Xf, Xv, Xt = standardise(X[fit_idx], X[val_idx], X[te])
    def to_t(a):
        return torch.tensor(a, dtype=torch.float32).unsqueeze(1).to(device)
    Xf, Xv, Xt = to_t(Xf), to_t(Xv), to_t(Xt)
    yf = torch.tensor(y[fit_idx], dtype=torch.long).to(device)
    yv = torch.tensor(y[val_idx], dtype=torch.long).to(device)

    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr,
                           weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()

    best_val, best_state, bad, ep = np.inf, None, 0, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xf))
        for i in range(0, len(perm) - batch + 1, batch):
            b = perm[i:i + batch]
            loss = crit(model(Xf[b]), yf[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            vl = crit(model(Xv), yv).item()
        if vl < best_val - 1e-4:
            best_val, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scores = torch.softmax(model(Xt), 1)[:, 1].cpu().numpy()

    auc = (roc_auc_score(y[te], scores)
           if len(np.unique(y[te])) > 1 else float("nan"))
    if verbose:
        print(f"    session {held_out}: n_test={int(te.sum()):3d}  "
              f"epochs={ep + 1:3d}  val_loss={best_val:.4f}  AUROC={auc:.3f}")
    return auc, scores


def run_loso(build, X, y, groups, *, seeds=(0, 1, 2, 3, 4), verbose=True,
             **kwargs):
    """Leave-one-session-out over several seeds.

    Returns a (n_seeds, n_sessions) array of AUROCs. Several seeds matter
    here: with ~80 test trials per fold, the spread across initialisations
    is not obviously smaller than the differences between models, and a
    single-seed comparison would not show that.
    """
    sessions = np.unique(groups)
    out = np.empty((len(seeds), len(sessions)))
    for i, s in enumerate(seeds):
        if verbose:
            print(f"  seed {s}")
        for j, sess in enumerate(sessions):
            out[i, j], _ = train_eval_fold(build, X, y, groups, sess,
                                           seed=s, verbose=verbose, **kwargs)
    return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
