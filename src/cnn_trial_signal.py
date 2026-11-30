"""Fixed multi-block CNN with fully session-separated early stopping.

Outer test session is never used for scaling, checkpoint choice or training.
One other whole session validates; three sessions fit. The validation session
is the next sorted session cyclically, fixed independently of labels/seeds.
Separate encoder calls preserve boundaries even for unequal block lengths.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from .operator_model import OneDEncoder


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 60
    batch: int = 32
    patience: int = 15
    lr: float = 1e-3
    weight_decay: float = 1e-2
    dropout: float = .3


class TrialCNN(nn.Module):
    def __init__(self, n_blocks, n_history=0, dropout=.3):
        super().__init__()
        if n_blocks < 0 or n_history < 0 or n_blocks + n_history == 0:
            raise ValueError("At least one input is required")
        self.n_blocks, self.n_history = n_blocks, n_history
        # Shared encoder weights; no convolution ever crosses a trial boundary.
        self.encoder = OneDEncoder(1, 16, grid_size=16, hidden_dim=32,
                                   dropout=dropout) if n_blocks else None
        self.head = nn.Sequential(nn.Dropout(dropout),
                                  nn.Linear(n_blocks * 17 * 16 + n_history, 20),
                                  nn.ReLU(), nn.Linear(20, 2))

    def forward(self, blocks, history):
        if len(blocks) != self.n_blocks or history.shape[1] != self.n_history:
            raise ValueError("Input blocks/history do not match architecture")
        encoded = [self.encoder(x).flatten(1) for x in blocks]
        if self.n_history:
            encoded.append(history)
        return self.head(torch.cat(encoded, dim=1))


def session_split(groups, held_out):
    sessions = sorted(np.unique(groups))
    if len(sessions) < 3 or held_out not in sessions:
        raise ValueError("Need at least three sessions and a valid test session")
    validation = sessions[(sessions.index(held_out) + 1) % len(sessions)]
    test = np.flatnonzero(groups == held_out)
    val = np.flatnonzero(groups == validation)
    fit = np.flatnonzero((groups != held_out) & (groups != validation))
    return fit, val, test


def standardise_blocks(blocks, fit):
    """A separate scalar mean/std per signal block, learned from fit only."""
    return tuple(((b - b[fit].mean()) / (b[fit].std() + 1e-12)).astype(np.float32)
                 for b in blocks)


def fit_fold(blocks, history, y, groups, held_out, seed, config=TrainingConfig()):
    fit, val, test = session_split(groups, held_out)
    if any(len(np.unique(y[idx])) < 2 for idx in (fit, val, test)):
        raise ValueError("Both classes required in fit, validation and test sessions")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    xs = [torch.from_numpy(x).unsqueeze(1) for x in standardise_blocks(blocks, fit)]
    h = torch.tensor(history, dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.long)
    model = TrialCNN(len(blocks), history.shape[1], config.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_loss, best_state, bad, best_epoch = float("inf"), None, 0, 0
    for epoch in range(config.epochs):
        model.train()
        order = fit[torch.randperm(len(fit)).numpy()]
        for start in range(0, len(order), config.batch):
            batch = order[start:start + config.batch]
            opt.zero_grad()
            loss = criterion(model([x[batch] for x in xs], h[batch]), labels[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = criterion(model([x[val] for x in xs], h[val]), labels[val]).item()
        if loss < best_loss - 1e-4:
            best_loss, best_epoch, bad = loss, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= config.patience:
            break
    if best_state is None:
        raise ValueError("Training failed to produce a finite validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        score = model([x[test] for x in xs], h[test]).softmax(1)[:, 1].numpy()
    return dict(auc=float(roc_auc_score(y[test], score)), scores=score.tolist(),
                test_indices=test.tolist(), best_epoch=best_epoch, epochs_run=epoch + 1,
                validation_session=str(groups[val[0]]),
                fit_sessions=sorted(np.unique(groups[fit]).tolist()),
                n_parameters=sum(p.numel() for p in model.parameters()))
