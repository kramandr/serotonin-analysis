"""Full 25-second Collection preference and fixed window localization fleet."""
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
from src.collection_windows import COHORTS, FEATURES, WINDOWS, BOUNDS, window_table, prepare
from src.pharmacology_switching import MODELS, classical_scores, mlp_fold
from src.cnn_trial_signal import TrainingConfig, fit_fold, session_split
from scripts.run_pharmacology_switching import metrics
from scripts.run_cnn_inference import atomic_json

OUT = ROOT / 'results/metrics/collection_preference_windows_v1'
STATE = {}


def initialise():
    torch.set_num_threads(1)
    STATE['limits'] = threadpool_limits(limits=1)
    views, _ = load_views(ROOT)
    STATE['data'] = {key + (cohort,): d for key, frame in views.items() for cohort, d in prepare(frame).items()}


def job_key(job):
    return '__'.join(job)


def execute(job):
    condition, region, channel, cohort, feature, model = job
    d = STATE['data'][condition, region, channel, cohort]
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
        condition, region, channel, cohort, feature, model = job
        d = data[condition, region, channel, cohort]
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
            meta = dict(condition=condition, region=region, channel=channel, cohort=cohort, feature=feature, model=model)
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
    keys = ['condition', 'region', 'channel', 'cohort', 'feature', 'model']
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
    labels = ['Full -5..20', '-5..0', '0..5', '5..10', '10..15', '15..20', 'Paper -1..4']
    for cohort in COHORTS:
        fig, axes = plt.subplots(3, 6, figsize=(20, 11), sharey=True)
        for row, condition in enumerate(CONDITIONS):
            for col, (region, channel) in enumerate((r, c) for r in ['DLS', 'DMS'] for c in ['470', '410', 'subtracted']):
                ax = axes[row, col]
                for model in MODELS:
                    q = summary[summary.condition.eq(condition) & summary.cohort.eq(cohort) &
                                summary.region.eq(region) & summary.channel.eq(channel) & summary.model.eq(model)]
                    q = q.set_index('feature').reindex(FEATURES)
                    ax.plot(range(len(FEATURES)), q.auc, marker='o', ms=3, label=model, lw=1)
                ax.axhline(.5, color='.5', ls='--', lw=.8)
                ax.set(ylim=(0, 1), title=f'{condition}: {region} {channel}',
                       xticks=range(len(FEATURES)), xticklabels=labels)
                ax.tick_params(axis='x', rotation=70, labelsize=8)
                if col == 0: ax.set_ylabel('Equal-mouse held-out AUROC')
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(f'Collection preference: {cohort} | fixed windows; no selected winner or null test')
        fig.tight_layout(rect=(0, 0, 1, .97))
        fig.savefig(OUT / f'comparison_{cohort}.png', dpi=150)
        fig.savefig(OUT / f'comparison_{cohort}.svg')
        plt.close(fig)
    text = f"""# Full Collection trace and fixed window preference decoding

Completed {len(summary)} comparisons and {n_fits} fits.
Target: preferred versus non-preferred choice of the Action preceding Collection.
Primary: rewarded collections; secondary: all collections. Same five mice, exact
trial IDs/labels, models, fitting settings and seed aggregation as Collection v1.

Full means all 500 supplied samples (-5 to +20 seconds). Five disjoint five-second
windows tile that full trace: -5..0, 0..5, 5..10, 10..15, 15..20. A separate -1..4
window follows Figure 4I's caption; 0..5 is also reported because its axis disagrees.
See windows.csv for exact sample indices and realized times. No resampling,
baseline subtraction, per-trial z scoring, hyperparameter tuning or feature search.
Each window is trained separately on the identical cohort/splits. This is temporal
localization, not leave-one-window-out removal or a causal attribution analysis.
All windows were fixed before fitting this extension; do not select an optimal
window and treat its test score as independent confirmation.

Frozen five models: mean logistic, PCA20 logistic, summary boosting, MLP and CNN.
Neural fits three mice/validates next cyclic mouse/tests fifth, seeds 0-4;
classical fits four/tests fifth. Scaling/PCA and reference prevalence use fitting
trials only. The MLP input layer grows with input length; CNN retains fixed adaptive
pooling. Same families/settings do not imply equal model capacity across lengths.
Average seeds within mouse, then mice equally. No null tests or inferential claims.
Long windows may include later movements or other trial events; their timing relative
to the next Action is not established here, so late decoding is retrospective.

The original collection_preference_v1 results remain separate and unchanged.
Native-signal and baseline-relative trace plots are descriptive; baseline-relative
plots subtract each trial's -5..-2.5 second mean for display ONLY. They do not modify
classifier inputs. Shaded bands show SEM across five mouse class means, not trial
independence or a significance test. Reward associations and very small mouse/class
cells constrain interpretation; retain 410 and supplied-subtracted views.

See summary.csv, mouse_scores.csv, folds.csv, predictions.csv, windows.csv,
cohort_counts.csv, trial_cohort.csv, pairing_audit.csv, split_audit.csv, manifest.json.
Trace plots and their plotted aggregates are in traces/; notebook 21 reads both.
"""
    (OUT / 'REPORT.md').write_text(text, encoding='utf-8')


def main(workers, audit_only=False):
    views, inventory = load_views(ROOT)
    data = {key + (cohort,): d for key, frame in views.items() for cohort, d in prepare(frame).items()}
    for condition in CONDITIONS:
        for cohort in COHORTS:
            reference = data[condition, 'DLS', '470', cohort]
            for (c, _, _, co), d in data.items():
                if c == condition and co == cohort:
                    for field in ['y', 'g', 'ids']:
                        np.testing.assert_array_equal(reference[field], d[field])
    jobs = [(c, r, ch, co, feature, model) for feature in FEATURES
            for c, r, ch, co in data for model in MODELS]
    n_fits = sum(len(np.unique(data[job[:4]]['g'])) *
                 (5 if job[-1] in ['mlp', 'cnn'] else 1) for job in jobs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'cache').mkdir(exist_ok=True)
    source_names = ['scripts/run_collection_windows.py', 'src/collection_windows.py', 'src/collection_preference.py', 'src/pharmacology_preference.py',
        'src/pharmacology_decoding.py', 'src/pharmacology_switching.py', 'src/cnn_trial_signal.py',
        'src/operator_model.py', 'src/decoding.py', 'src/features.py', 'src/data.py',
        'scripts/run_pharmacology_switching.py', 'scripts/run_cnn_inference.py',
        'data/processed/research_foundation_v1/source_inventory.csv']
    sources = [ROOT / p for p in source_names] + [ROOT / p for p in inventory.source_file]
    manifest = dict(protocol='collection-preference-windows-v1', cohorts=COHORTS,
        target='Action preceding Collection choice == pre-session preferred_option: preferred=1, non-preferred=0',
        features={k: [v.start, v.stop] for k, v in WINDOWS.items()}, models=MODELS,
        conditions=CONDITIONS, training=TrainingConfig().__dict__, neural_seeds=list(range(5)),
        predictors='Signal only; no reward, preference bit, next choice, or previous trial input',
        scope='Rewarded collections primary; all collections secondary; standalone descriptive decoding; no operators or nulls', alignment='Collection', trace_samples=500, window_bounds={k: list(v) for k, v in BOUNDS.items()}, window_endpoint='half-open except +20 included', analysis='full trace plus fixed isolated-window localization; no window selection',
        baseline='Constant positive prevalence of fitting mice; excludes validation/test labels',
        versions=dict(numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__),
        source_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    path = OUT / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        # An audit has no fitted artifacts to preserve. Freeze once training starts.
        if any((OUT / 'cache').iterdir()) or (OUT / 'run.lock').exists() or (OUT / 'run.json').exists():
            raise ValueError('Manifest mismatch; preserve existing fleet')
    atomic_json(path, manifest)
    window_table().to_csv(OUT / 'windows.csv', index=False)
    counts = []
    trials, audits, splits = [], [], []
    for (c, r, ch, co), d in data.items():
        for mouse in sorted(np.unique(d['g'])):
            y = d['y'][d['g'] == mouse]
            counts.append(dict(condition=c, region=r, channel=ch, cohort=co, mouse=mouse,
                               n=len(y), preferred=int(y.sum()), non_preferred=int((1-y).sum())))
        meta = dict(condition=c, region=r, channel=ch, cohort=co)
        trials.append(d['trials'].drop(columns='signal').assign(**meta))
        if co == COHORTS[0]:
            audits.append(d['pairing_audit'].assign(condition=c, region=r, channel=ch))
        for mouse in sorted(np.unique(d['g'])):
            fit, val, test = session_split(d['g'], mouse)
            for role, idx in [('fit', fit), ('validation', val), ('test', test)]:
                splits.append(dict(**meta, held_out=mouse, role=role,
                    mice=','.join(sorted(np.unique(d['g'][idx]))), n=len(idx),
                    preferred=int(d['y'][idx].sum()), non_preferred=int((1-d['y'][idx]).sum())))
    pd.concat(trials).to_csv(OUT / 'trial_cohort.csv', index=False)
    pd.concat(audits).to_csv(OUT / 'pairing_audit.csv', index=False)
    pd.DataFrame(splits).to_csv(OUT / 'split_audit.csv', index=False)
    pd.DataFrame(counts).to_csv(OUT / 'cohort_counts.csv', index=False)
    if audit_only:
        print(pd.DataFrame(counts).query("region == 'DLS' and channel == '470'").to_string(index=False))
        print(f'Audited {len(jobs)} tasks / {n_fits} fits; no training launched.', flush=True)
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
                                         requested_tasks=len(jobs), fits=n_fits))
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
