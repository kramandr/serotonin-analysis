"""Matched historical post-action Win/Loss baseline; resumable per fit.

Run with .venv-cnn/Scripts/python.exe scripts/run_winloss_baseline.py.
Use --phase observed for observed scores only; --smoke uses separate outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.data import POST_WINDOW, TIME, get_xy, load_all
from src.decoding import make_models, represent
from src.deep_baselines import CNNClassifier, MLPClassifier, train_eval_fold
from src.trial_inference import permutation_index, permutation_p

KEYS = ['mean_only', 'logreg_raw', 'hgb_summary', 'mlp_trial', 'mlp_session',
        'cnn_trial', 'cnn_session']


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def publish(out, seeds, groups, requested):
    expected = {(k, s, str(g)) for k in KEYS for s in (seeds if k.startswith(('mlp', 'cnn')) else [0])
                for g in np.unique(groups)}
    def read(name):
        path = out / 'cache' / f'{name}.json'
        if not path.exists():
            return None
        rows = json.loads(path.read_text())
        if len(rows) != len(expected) or {(r['model'], r['seed'], r['session']) for r in rows} != expected:
            return None
        return pd.DataFrame(rows)
    obs = read('observed')
    status = dict(observed_complete=obs is not None, requested_permutations=requested,
                  complete_permutations={})
    if obs is None:
        write_json(out / 'status.json', status)
        return
    obs.to_csv(out / 'folds.csv', index=False)
    summary = obs.groupby('model').auc.mean().reindex(KEYS).rename('mean_auroc').to_frame()
    seed_means = obs.groupby(['model', 'seed']).auc.mean()
    summary['sd_across_seeds'] = seed_means.groupby('model').std()
    for kind in ['label', 'circular']:
        completed = [(i, read(f'{kind}_{i:04d}')) for i in range(requested)]
        completed = [(i, r) for i, r in completed if r is not None]
        null = np.array([r.groupby('model').auc.mean().reindex(KEYS).to_numpy()
                         for _, r in completed]).reshape(-1, len(KEYS))
        np.save(out / f'{kind}_null.npy', null)
        write_json(out / f'{kind}_columns.json', dict(models=KEYS, iterations=[i for i, _ in completed]))
        status['complete_permutations'][kind] = len(null)
        # Never publish partial-run p-values as finished inference.
        if len(null) == requested and requested:
            p, corrected = permutation_p(summary.mean_auroc.to_numpy(), null)
            summary[f'{kind}_p'] = p
            summary[f'{kind}_p_fwer7'] = corrected
    summary.to_csv(out / 'summary.csv')
    contrasts = []
    for model in ['mlp', 'cnn']:
        a = obs[obs.model == f'{model}_trial'].set_index(['seed', 'session']).auc
        b = obs[obs.model == f'{model}_session'].set_index(['seed', 'session']).auc
        for (seed, session), delta in (b-a).items():
            contrasts.append(dict(model=model, seed=seed, session=session, session_minus_trial_auc=delta))
    pd.DataFrame(contrasts).to_csv(out / 'validation_differences.csv', index=False)
    write_json(out / 'status.json', status)


def main(args):
    torch.set_num_threads(1)
    seeds = [0] if args.smoke else [0, 1, 2, 3, 4]
    epochs = 2 if args.smoke else 60
    count = 1 if args.smoke else args.n_perm
    out = ROOT / 'results/metrics' / ('winloss_baseline_smoke' if args.smoke else 'winloss_baseline')
    (out / 'cache').mkdir(parents=True, exist_ok=True)
    df = load_all(ROOT / 'data/raw')
    X, y, groups = get_xy(df, 'is_win', POST_WINDOW, event_type='Action')
    assert X.shape == (408, 98) and len(np.unique(groups)) == 5
    act = df[df.event_type == 'Action']
    cohort = act[['session', 'row_in_file', 'outcome']].copy()
    cohort.to_csv(out / 'cohort.csv', index=False)
    sources = ['scripts/run_winloss_baseline.py', 'src/data.py', 'src/features.py',
               'src/decoding.py', 'src/deep_baselines.py', 'src/operator_model.py',
               'src/cnn_trial_signal.py', 'src/trial_inference.py']
    manifest = dict(protocol='winloss-matched-v1', seeds=seeds, epochs=epochs,
                    n_trials=408, shape=list(X.shape), target='is_win',
                    time_bounds=TIME[POST_WINDOW.indices()][[0, -1]].tolist(),
                    data_sha256=hashlib.sha256(X.tobytes()+y.tobytes()+cohort.to_csv(index=False).encode()).hexdigest(),
                    source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  sklearn=sklearn.__version__, torch=torch.__version__),
                    correction_family=KEYS, permutation_seed=3103,
                    neural_training=dict(batch=32, lr=.001, weight_decay=.01, patience=15,
                                         dropout=.3, gradient_clip=1., min_improvement=.0001),
                    interpretation='Exploratory reuse of five recordings; circular null assumes stationarity; '
                    'label null assumes exchangeability. Seed SD is not population uncertainty. '
                    'Only early-stopping split changes for neural comparisons; historical batch handling preserved.')
    path = out / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Manifest mismatch; preserve old results and choose a fresh output directory')
    write_json(path, manifest)
    models = make_models()
    Z = {k: represent(X, rep) for k, (_, rep) in models.items()}
    deadline = time.monotonic() + args.budget_minutes*60 if args.budget_minutes else float('inf')
    jobs = [('observed', y)]
    if args.phase == 'all':
        for kind in ['label', 'circular']:
            for i in range(count):
                idx = permutation_index(groups, None, kind, 3103, i)
                jobs.append((f'{kind}_{i:04d}', y[idx]))
    for name, labels in jobs:
        cache = out / 'cache' / f'{name}.json'
        rows = json.loads(cache.read_text()) if cache.exists() else []
        done = {(r['model'], r['seed'], r['session']) for r in rows}
        for key in KEYS:
            for seed in seeds if key.startswith(('mlp', 'cnn')) else [0]:
                for session in np.unique(groups):
                    if (key, seed, str(session)) in done:
                        continue
                    if time.monotonic() >= deadline:
                        publish(out, seeds, groups, count)
                        print('Budget reached; saved per-fit progress. Rerun to resume.', flush=True)
                        return
                    if key in models:
                        test = groups == session
                        estimator = clone(models[key][0]).fit(Z[key][~test], labels[~test])
                        scores = estimator.predict_proba(Z[key][test])[:, 1]
                        auc = roc_auc_score(labels[test], scores)
                    else:
                        model, validation = key.split('_')
                        build = (lambda: MLPClassifier(98)) if model == 'mlp' else (lambda: CNNClassifier())
                        auc, scores = train_eval_fold(build, X, labels, groups, session,
                                                      epochs=epochs, seed=seed, validation=validation)
                    rows.append(dict(model=key, seed=seed, session=str(session), auc=float(auc),
                                     scores=scores.tolist(), test_indices=np.flatnonzero(groups == session).tolist()))
                    write_json(cache, rows)
        publish(out, seeds, groups, count)
        print(f'{name}: complete', flush=True)
    publish(out, seeds, groups, count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['observed', 'all'], default='all')
    parser.add_argument('--n-perm', type=int, default=199)
    parser.add_argument('--budget-minutes', type=float)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.n_perm < 1 or (args.budget_minutes is not None and args.budget_minutes <= 0):
        parser.error('Counts and budget must be positive')
    with threadpool_limits(limits=1):
        main(args)
