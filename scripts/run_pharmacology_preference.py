"""Resumable current-trial preferred/non-preferred decoding fleet."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_limits
from src.pharmacology_decoding import CONDITIONS, load_views
from src.pharmacology_preference import FEATURES, WINDOWS, prepare
from src.pharmacology_switching import MODELS, classical_scores, mlp_fold
from src.cnn_trial_signal import TrainingConfig, fit_fold, session_split
from scripts.run_pharmacology_switching import metrics
from scripts.run_cnn_inference import atomic_json

OUT = ROOT / 'results/metrics/pharmacology_preference_v1'
STATE = {}


def initialise():
    torch.set_num_threads(1)
    STATE['limits'] = threadpool_limits(limits=1)
    views, _ = load_views(ROOT)
    STATE['data'] = {key: prepare(frame) for key, frame in views.items()}


def job_key(job):
    return '__'.join(job)


def execute(job):
    condition, region, channel, feature, model = job
    d = STATE['data'][condition, region, channel]
    y, g, ids = d['y'], d['g'], d['ids']
    blocks = d['blocks'][feature]
    history = np.empty((len(y), 0), np.float32)
    path = OUT / 'cache' / (job_key(job) + '.json')
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {(row['mouse'], row['seed']) for row in rows}
    neural = model in ['mlp', 'cnn']
    for seed in range(5) if neural else [0]:
        for mouse in sorted(np.unique(g)):
            if (mouse, seed) in done:
                continue
            test = np.flatnonzero(g == mouse)
            training = {}
            if neural:
                result = (fit_fold if model == 'cnn' else mlp_fold)(
                    blocks, history, y, g, mouse, seed, TrainingConfig())
                np.testing.assert_array_equal(result['test_indices'], test)
                score = np.asarray(result['scores'], dtype=np.float64)
                fit, val, _ = session_split(g, mouse)
                validation_mouse = str(g[val[0]])
                training = {k: v for k, v in result.items() if k not in
                            ['scores', 'test_indices', 'auc', 'fit_sessions', 'validation_session']}
            else:
                fit = np.flatnonzero(g != mouse)
                validation_mouse = None
                score = classical_scores(model, blocks, history, y, fit, test)
            baseline = np.full(len(test), y[fit].mean())
            rows.append(dict(mouse=str(mouse), seed=seed, scores=score.tolist(),
                labels=y[test].tolist(), trial_ids=ids[test].tolist(), n_test=len(test),
                positives=int(y[test].sum()), prevalence=float(y[test].mean()),
                fit_mice=sorted(np.unique(g[fit]).tolist()), validation_mouse=validation_mouse,
                training_prevalence=float(y[fit].mean()),
                baseline_metrics=metrics(y[test], baseline),
                **metrics(y[test], score), **training))
            atomic_json(path, rows)
    return job_key(job)


def publish(data, jobs):
    folds = []
    pending = OUT / 'predictions.pending.csv'
    first = True
    for job in jobs:
        condition, region, channel, feature, model = job
        d = data[condition, region, channel]
        rows = json.loads((OUT / 'cache' / (job_key(job) + '.json')).read_text())
        expected = {(m, s) for m in np.unique(d['g']) for s in
                    (range(5) if model in ['mlp', 'cnn'] else [0])}
        assert len(rows) == len(expected) and {(r['mouse'], r['seed']) for r in rows} == expected
        predictions = []
        for row in rows:
            test = d['g'] == row['mouse']
            np.testing.assert_array_equal(row['trial_ids'], d['ids'][test])
            np.testing.assert_array_equal(row['labels'], d['y'][test])
            assert row['mouse'] not in row['fit_mice']
            assert row['mouse'] != row['validation_mouse']
            if model in ['mlp', 'cnn']:
                fit, val, _ = session_split(d['g'], row['mouse'])
                assert row['validation_mouse'] == str(d['g'][val[0]])
            else:
                fit = np.flatnonzero(~test)
                assert row['validation_mouse'] is None
            assert row['fit_mice'] == sorted(np.unique(d['g'][fit]).tolist())
            np.testing.assert_allclose(row['training_prevalence'], d['y'][fit].mean())
            reference = metrics(d['y'][test], np.full(test.sum(), d['y'][fit].mean()))
            for name, value in reference.items():
                np.testing.assert_allclose(value, row['baseline_metrics'][name], atol=1e-12)
            for name, value in metrics(d['y'][test], row['scores']).items():
                np.testing.assert_allclose(value, row[name], atol=1e-12)
            meta = dict(condition=condition, region=region, channel=channel, feature=feature, model=model)
            fold = {k: v for k, v in row.items() if k not in
                    ['scores', 'labels', 'trial_ids', 'baseline_metrics']}
            fold.update({f'baseline_{k}': v for k, v in row['baseline_metrics'].items()})
            fold.update(delta_auc=row['auc'] - row['baseline_metrics']['auc'],
                        log_loss_improvement=row['baseline_metrics']['log_loss'] - row['log_loss'],
                        brier_improvement=row['baseline_metrics']['brier'] - row['brier'])
            folds.append(dict(**meta, **fold))
            predictions.extend(dict(**meta, mouse=row['mouse'], seed=row['seed'], trial_id=i,
                                    label=int(y), score=float(s)) for i, y, s in
                               zip(d['ids'][test], d['y'][test], row['scores']))
        pd.DataFrame(predictions).to_csv(pending, mode='w' if first else 'a', header=first, index=False)
        first = False
    pending.replace(OUT / 'predictions.csv')
    frame = pd.DataFrame(folds)
    frame.to_csv(OUT / 'folds.csv', index=False)
    keys = ['condition', 'region', 'channel', 'feature', 'model']
    names = list(metrics(np.array([0, 1]), [.2, .8]))
    names += ['prevalence', 'training_prevalence', 'delta_auc', 'log_loss_improvement', 'brier_improvement']
    names += ['baseline_' + k for k in metrics(np.array([0, 1]), [.2, .8])]
    mice = frame.groupby(keys + ['mouse'])[names].mean().reset_index()
    mice.to_csv(OUT / 'mouse_scores.csv', index=False)
    summary = mice.groupby(keys)[names].mean().reset_index()
    summary.to_csv(OUT / 'summary.csv', index=False)
    report(summary, len(frame))


def report(summary, n_fits):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharey=True)
    for row, condition in enumerate(CONDITIONS):
        for col, feature in enumerate(FEATURES):
            ax = axes[row, col]
            for model in MODELS:
                q = summary[summary.condition.eq(condition) & summary.feature.eq(feature) & summary.model.eq(model)]
                q = q.set_index(['region', 'channel']).reindex(
                    [(r, c) for r in ['DLS', 'DMS'] for c in ['470', '410', 'subtracted']])
                ax.plot(range(6), q.auc, marker='o', ms=3, label=model)
            ax.axhline(.5, color='.5', ls='--', lw=.8)
            ax.set(ylim=(0, 1), title=f'{condition}: {feature}', xticks=range(6),
                   xticklabels=['DLS 470', 'DLS 410', 'DLS sub', 'DMS 470', 'DMS 410', 'DMS sub'])
            ax.tick_params(axis='x', rotation=45)
            if col == 0: ax.set_ylabel('Equal-mouse held-out AUROC')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / 'comparison.png', dpi=180)
    fig.savefig(OUT / 'comparison.svg')
    plt.close(fig)
    text = f'''# Current-trial preferred-option decoding

Completed {len(summary)} model/view/window comparisons and {n_fits} fits.
Preferred=1 means current Action choice equals its recorded pre-session preferred_option;
non-preferred=0 pools the other three complete wheel/rotation choices. best_option,
next_choice, and reward do not define the target or enter predictors. The supplied
RightW_RightW spelling is preserved with exact label matching, as in the switching fleet. All observed
Actions, including first/last trials, are eligible. Each input is from that Action only.

Pre indices [0,98), post [100,198), full [0,200). Historical matched pre/post windows
omit four samples included in full. Full/post describe same-trial associations;
they are not prospective choice predictions. Fixed five-model settings, five neural
seeds, and whole-mouse separation follow the switching fleet. Classical fits four
mice; neural fits three and validates the next cyclic mouse. Training-prevalence
references use only fitting mice and are matched to each procedure's split.

Means average seeds within mouse, then mice equally. Accuracy at .5 and average
precision require prevalence context. Overlapping folds/seeds are not independent
animal replicates. No null inference, model superiority, treatment-effect, causal,
or serotonin-specific claims are justified by these descriptive scores.

See summary.csv, mouse_scores.csv, folds.csv, predictions.csv, cohort_counts.csv,
manifest.json and comparison.png. Existing experiments and caches are preserved.
'''
    (OUT / 'REPORT.md').write_text(text, encoding='utf-8')


def main(workers, audit_only=False):
    views, inventory = load_views(ROOT)
    data = {key: prepare(frame) for key, frame in views.items()}
    for condition in CONDITIONS:
        reference = data[condition, 'DLS', '470']
        for (c, _, _), d in data.items():
            if c == condition:
                for field in ['y', 'g', 'ids']:
                    np.testing.assert_array_equal(reference[field], d[field])
    jobs = [(c, r, ch, feature, model) for c, r, ch in data for feature in FEATURES for model in MODELS]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'cache').mkdir(exist_ok=True)
    source_names = ['scripts/run_pharmacology_preference.py', 'src/pharmacology_preference.py',
        'src/pharmacology_decoding.py', 'src/pharmacology_switching.py', 'src/cnn_trial_signal.py',
        'src/operator_model.py', 'src/decoding.py', 'src/features.py', 'src/data.py',
        'scripts/run_pharmacology_switching.py', 'scripts/run_cnn_inference.py',
        'data/processed/research_foundation_v1/source_inventory.csv']
    sources = [ROOT / p for p in source_names] + [ROOT / p for p in inventory.source_file]
    manifest = dict(protocol='pharmacology-preference-v1',
        target='Same Action choice == pre-session preferred_option: preferred=1, non-preferred=0',
        features={k: [v.start, v.stop] for k, v in WINDOWS.items()}, models=MODELS,
        conditions=CONDITIONS, training=TrainingConfig().__dict__, neural_seeds=list(range(5)),
        predictors='Signal only; no reward, preference bit, next choice, or previous trial input',
        scope='All Actions; descriptive held-out-mouse decoding; no operators or nulls',
        baseline='Constant positive prevalence of fitting mice; excludes validation/test labels',
        versions=dict(numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__),
        source_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    path = OUT / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        # An audit has no fitted artifacts to preserve. Freeze once training starts.
        if any((OUT / 'cache').iterdir()) or (OUT / 'run.lock').exists() or (OUT / 'run.json').exists():
            raise ValueError('Manifest mismatch; preserve existing fleet')
    atomic_json(path, manifest)
    counts = []
    for (c, r, ch), d in data.items():
        for mouse in sorted(np.unique(d['g'])):
            y = d['y'][d['g'] == mouse]
            counts.append(dict(condition=c, region=r, channel=ch, mouse=mouse,
                               n=len(y), preferred=int(y.sum()), non_preferred=int((1-y).sum())))
    pd.DataFrame(counts).to_csv(OUT / 'cohort_counts.csv', index=False)
    if audit_only:
        print(pd.DataFrame(counts).query("region == 'DLS' and channel == '470'").to_string(index=False))
        print(f'Audited {len(jobs)} tasks / 3510 fits; no training launched.', flush=True)
        return
    lock = OUT / 'run.lock'
    with lock.open('x') as handle:
        json.dump(dict(pid=os.getpid()), handle)
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialise) as pool:
            active = {pool.submit(execute, job): job for job in jobs}
            completed = 0
            while active:
                finished, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
                for future in finished:
                    key = future.result()
                    active.pop(future)
                    completed += 1
                    print(f'Completed {completed}/{len(jobs)}: {key}', flush=True)
                atomic_json(OUT / 'run.json', dict(state='running', pid=os.getpid(), workers=workers,
                    completed_tasks=completed, requested_tasks=len(jobs)))
        publish(data, jobs)
        atomic_json(OUT / 'run.json', dict(state='complete', completed_tasks=len(jobs),
                                         requested_tasks=len(jobs), fits=3510))
    except BaseException as error:
        atomic_json(OUT / 'run.json', dict(state='failed', error=repr(error)))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main(args.workers, args.audit_only)
