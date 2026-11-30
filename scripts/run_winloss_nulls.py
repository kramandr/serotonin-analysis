"""Parallel, resumable production nulls for the matched Win/Loss baseline.

Requires completed observed fits. Each worker owns a separate draw cache.
"""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from scripts.run_winloss_baseline import KEYS, publish
from scripts.run_cnn_inference import atomic_json as write_json
from src.data import POST_WINDOW, get_xy, load_all
from src.decoding import make_models, represent
from src.deep_baselines import CNNClassifier, MLPClassifier, train_eval_fold
from src.trial_inference import permutation_index

STATE = {}


def initialise(out):
    torch.set_num_threads(1)
    # Retain this controller for the entire worker lifetime.
    STATE['thread_limits'] = threadpool_limits(limits=1)
    X, y, groups = get_xy(load_all(ROOT/'data/raw'), 'is_win', POST_WINDOW)
    models = make_models()
    STATE.update(out=Path(out), X=X, y=y, groups=groups, models=models,
                 Z={k: represent(X, rep) for k, (_, rep) in models.items()})


def execute(job):
    kind, iteration = job
    s = STATE
    X, groups = s['X'], s['groups']
    labels = s['y'][permutation_index(groups, None, kind, 3103, iteration)]
    path = s['out']/'cache'/f'{kind}_{iteration:04d}.json'
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {(r['model'], r['seed'], r['session']) for r in rows}
    for key in KEYS:
        for seed in range(5) if key.startswith(('cnn', 'mlp')) else [0]:
            for session in np.unique(groups):
                if (key, seed, str(session)) in done:
                    continue
                test = groups == session
                if key in s['models']:
                    estimator = clone(s['models'][key][0]).fit(s['Z'][key][~test], labels[~test])
                    scores = estimator.predict_proba(s['Z'][key][test])[:, 1]
                    auc = roc_auc_score(labels[test], scores)
                else:
                    model, validation = key.split('_')
                    build = (lambda: MLPClassifier(98)) if model == 'mlp' else (lambda: CNNClassifier())
                    auc, scores = train_eval_fold(build, X, labels, groups, session,
                                                 epochs=60, seed=seed, validation=validation)
                rows.append(dict(model=key, seed=seed, session=str(session), auc=float(auc),
                                 scores=scores.tolist(), test_indices=np.flatnonzero(test).tolist()))
                write_json(path, rows)
    return kind, iteration


def main(args):
    from scripts.report_winloss_baseline import main as report
    out = ROOT/'results/metrics/winloss_baseline'
    manifest = json.loads((out/'manifest.json').read_text())
    for source, digest in manifest['source_sha256'].items():
        if hashlib.sha256((ROOT/source).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source changed: {source}')
    if manifest['seeds'] != list(range(5)) or manifest['epochs'] != 60:
        raise ValueError('Production observed protocol required')
    X, y, groups = get_xy(load_all(ROOT/'data/raw'), 'is_win', POST_WINDOW)
    # The original runner performs full data fingerprint verification on resume.
    from scripts import run_winloss_baseline as baseline
    baseline.write_json = write_json
    baseline.main(argparse.Namespace(smoke=False, n_perm=args.n_perm, budget_minutes=None, phase='observed'))
    if not json.loads((out/'status.json').read_text())['observed_complete']:
        raise ValueError('Observed fits required')
    lock = out/'nulls.lock'
    with lock.open('x') as stream:
        json.dump(dict(pid=os.getpid(), workers=args.workers), stream)
    provenance = dict(sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      n_perm=args.n_perm)
    old = out/'null_runner.json'
    if old.exists() and json.loads(old.read_text()) != provenance:
        previous = json.loads(old.read_text())
        if previous == dict(sha256='12f0d19ec413de707e80631a90d8a1792c0bb26842d4851eeee532c8b3f39a58',
                            n_perm=args.n_perm):
            write_json(out/'null_runner_io_amendment.json', dict(previous=previous, current=provenance,
                       reason='IO-only retry of transient Windows atomic replace PermissionError; '
                              'training, null draws and statistics unchanged; existing fits retained.'))
        else:
            lock.unlink()
            raise ValueError('Null runner changed; preserve existing caches')
    write_json(old, provenance)
    run = dict(state='running', pid=os.getpid(), workers=args.workers)
    write_json(out/'run.json', run)
    try:
        expected = 115
        jobs = []
        # Interleave null types so both sensitivities accumulate together.
        for i in range(args.n_perm):
            for kind in ['label', 'circular']:
                path = out/'cache'/f'{kind}_{i:04d}.json'
                if not path.exists() or len(json.loads(path.read_text())) != expected:
                    jobs.append((kind, i))
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialise, initargs=(str(out),)) as pool:
            pending = iter(jobs)
            active = {}
            def submit():
                job = next(pending, None)
                if job is not None:
                    active[pool.submit(execute, job)] = job
            for _ in range(args.workers):
                submit()
            while active:
                finished, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
                for future in finished:
                    job = active.pop(future)
                    future.result()
                    print(f'Completed {job}', flush=True)
                    submit()
                if finished:
                    publish(out, list(range(5)), groups, args.n_perm)
                    report()
                write_json(out/'run.json', dict(state='running', pid=os.getpid(), workers=args.workers,
                                                active=list(active.values())))
        publish(out, list(range(5)), groups, args.n_perm)
        report()
        run['state'] = 'complete'
    except BaseException as error:
        run.update(state='failed', error=repr(error))
        raise
    finally:
        write_json(out/'run.json', run)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--n-perm', type=int, default=199)
    args = parser.parse_args()
    if args.workers < 1 or args.n_perm < 1:
        parser.error('Positive worker and permutation counts required')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main(args)
