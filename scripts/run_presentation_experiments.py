"""Frozen descriptive presentation experiments; preserves all earlier suites.

Saline uses the original time grid and filename mouse IDs per the user's
6 November clarification. No formal new p-values are produced.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits
from src.data import LABEL_COLUMNS, load_all, PRE_WINDOW, POST_WINDOW, get_xy
from src.trial_signal import build_signal_pairs
from src.deep_baselines import CNNClassifier, train_eval_fold
from scripts.run_cnn_inference import atomic_json

OUT = ROOT / 'results/metrics/presentation_experiments_v1'
CHANNELS = ['470', '410', 'subtracted']


def saline_views():
    """Join by recording and exact event annotations before extracting arrays."""
    inv = pd.read_csv(ROOT/'data/processed/research_foundation_v1/source_inventory.csv')
    inv = inv[inv.dataset.eq('pharmacology') & inv.condition.eq('saline')]
    result = {}
    for region, records in inv.groupby('region', sort=True):
        views = {c: [] for c in CHANNELS}
        for recording, files in records.groupby('candidate_recording', sort=True):
            if sorted(files.processing) != sorted(CHANNELS):
                raise ValueError(f'Incomplete/duplicate channel set: {region}/{recording}')
            reference = None
            for item in files.itertuples():
                path = ROOT/item.source_file
                if hashlib.sha256(path.read_bytes()).hexdigest() != item.sha256:
                    raise ValueError(f'Input changed: {path}')
                rows = []
                with path.open(newline='', encoding='utf-8-sig') as handle:
                    for i, row in enumerate(csv.reader(handle)):
                        if len(row) != 8 or not row[7].strip().startswith('[') or not row[7].strip().endswith(']'):
                            raise ValueError(f'Malformed row: {path}:{i}')
                        labels = [v.strip() for v in row[:7]]
                        signal = np.array([float(v) for v in row[7].strip()[1:-1].split()])
                        if not np.isfinite(signal).all():
                            raise ValueError(f'Nonfinite samples: {path}:{i}')
                        if labels[2] == 'Action' and len(signal) != 200:
                            raise ValueError(f'Unexpected Action length: {path}:{i}')
                        rows.append(dict(zip(LABEL_COLUMNS, labels), session=recording,
                                         row_in_file=i, signal=signal))
                frame = pd.DataFrame(rows)
                labels = frame[LABEL_COLUMNS+['row_in_file']]
                if reference is None:
                    reference = labels
                else:
                    pd.testing.assert_frame_equal(reference, labels)
                views[item.processing].append(frame)
        result[region] = {c: pd.concat(parts, ignore_index=True) for c, parts in views.items()}
    return result, inv


def arrays(events):
    actions = events[events.event_type.eq('Action')].sort_values(['session', 'row_in_file']).reset_index(drop=True)
    x = np.stack(actions.signal)
    return actions, x


def transitions(actions, x):
    previous, current = [], []
    for _, group in actions.groupby('session', sort=True):
        idx = group.index.to_numpy()
        previous.extend(idx[:-1]); current.extend(idx[1:])
    previous, current = np.asarray(previous), np.asarray(current)
    if not np.array_equal(actions.iloc[previous].next_choice, actions.iloc[current].choice):
        raise ValueError('Broken next-choice links')
    a, b = actions.iloc[previous], actions.iloc[current]
    y = (a.choice.to_numpy() != b.choice.to_numpy()).astype(int)
    h = np.column_stack([a.outcome.eq('Win'), a.choice.eq(a.preferred_option)]).astype(int)
    ids = np.array([f'{s}:{r}->{t}' for s,r,t in zip(a.session,a.row_in_file,b.row_in_file)])
    return y, h, a.session.to_numpy(), ids, x[previous], x[current, :100], previous, current


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=5000))


def scalar_blocks(*blocks):
    # A fixed one-mean-per-trace representation, kept separate at boundaries.
    return np.column_stack([b.mean(axis=1) for b in blocks])


def fit_cv(x, y, groups, ids, model):
    folds, predictions = [], []
    for session in sorted(np.unique(groups)):
        test = groups == session
        if len(np.unique(y[~test])) < 2:
            raise ValueError(f'Single-class training labels: {session}')
        estimator = clone(model).fit(x[~test], y[~test])
        scores = estimator.predict_proba(x[test])[:, 1]
        auc = roc_auc_score(y[test], scores) if len(np.unique(y[test])) == 2 else np.nan
        folds.append(dict(session=session, auc=auc, log_loss=log_loss(y[test], scores, labels=[0,1]),
                          n_test=int(test.sum()), positives=int(y[test].sum()), seed=0))
        predictions.extend(dict(session=session, trial_id=i, label=int(v), score=float(s), seed=0)
                           for i,v,s in zip(ids[test], y[test], scores))
    return folds, predictions


def run_task(key, x, y, groups, ids, neural=False):
    path = OUT/'cache'/f'{key}.json'
    if path.exists():
        return json.loads(path.read_text())
    if neural:
        folds, predictions = [], []
        for seed in range(5):
            for session in sorted(np.unique(groups)):
                auc, scores = train_eval_fold(lambda: CNNClassifier(), x, y, groups, session,
                                              epochs=60, seed=seed, validation='session')
                test = groups == session
                folds.append(dict(session=session, auc=float(auc), seed=seed, n_test=int(test.sum()),
                                  positives=int(y[test].sum()), log_loss=log_loss(y[test], scores, labels=[0,1])))
                predictions.extend(dict(session=session, trial_id=i, label=int(v), score=float(s), seed=seed)
                                   for i,v,s in zip(ids[test], y[test], scores))
    else:
        folds, predictions = fit_cv(x, y, groups, ids, logistic())
    result = dict(key=key, folds=folds, predictions=predictions)
    atomic_json(path, result)
    print(f'Completed {key}: AUROC {np.nanmean([r["auc"] for r in folds]):.4f}', flush=True)
    return result


def main(include_cnn):
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'cache').mkdir(exist_ok=True)
    views, inv = saline_views()
    sources = [Path(__file__), ROOT/'src/data.py', ROOT/'src/deep_baselines.py',
               ROOT/'src/operator_model.py', ROOT/'src/trial_signal.py',
               ROOT/'data/processed/research_foundation_v1/source_inventory.csv']
    sources += [ROOT/p for p in inv.source_file] + list((ROOT/'data/raw').glob('*Channel_1_Event_470.csv'))
    manifest = dict(protocol='presentation-experiments-v1', seeds=list(range(5)), C=1., epochs=60,
        include_cnn=include_cnn, versions=dict(numpy=np.__version__,sklearn=sklearn.__version__,torch=torch.__version__),
        source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        timing='User confirmed saline header/time grid is the same as original on 2026-11-06. POST indices 100:198; previous full=0:200; next pre=0:100. Absolute inter-action timestamps remain unavailable.',
        grouping='User directs treating filename prefixes as the same mice across sessions. Five held-out mice per region; one saline recording per mouse. Regions/channels are separate paired views, never independent animals.',
        inference='New fits descriptive; no new p-values. Five mouse points, not seed SD as uncertainty. No causal or prospective claims.')
    m = OUT/'manifest.json'
    if m.exists() and json.loads(m.read_text()) != manifest:
        raise ValueError('Manifest mismatch; preserve existing outputs')
    atomic_json(m, manifest)
    results, counts = [], []

    def add(dataset, channel, target, feature, x, y, g, ids, model='mean_logistic'):
        key = '__'.join([dataset,channel,target,feature,model])
        r = run_task(key,x,y,g,ids,neural=model=='cnn_session')
        results.append(dict(dataset=dataset,channel=channel,target=target,feature=feature,model=model,**r))

    events = load_all(ROOT/'data/raw')
    actions = events[events.event_type.eq('Action')].sort_values(['session','row_in_file']).reset_index(drop=True)
    ids = np.array([f'{s}:{r}' for s,r in zip(actions.session,actions.row_in_file)])
    for window in [PRE_WINDOW, POST_WINDOW]:
        x,y,g = get_xy(events,'is_win',window)
        add('original','470','outcome',window.name,scalar_blocks(x),y.astype(int),g,ids)

    # Reuse the completed whole-session CNN pre/post scores after manifest verification.
    base = ROOT/'results/metrics/matched_neural_prepost_v1'
    old = json.loads((base/'manifest.json').read_text())
    for source,digest in old['post_manifest']['source_sha256'].items():
        if hashlib.sha256((ROOT/source).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Old CNN source mismatch: {source}')
    for feature, path in [('pre',base/'pre_cache.json'),('post',ROOT/'results/metrics/winloss_baseline/cache/observed.json')]:
        rows=json.loads(path.read_text())
        rows=[r for r in rows if r['model']==('cnn' if feature=='pre' else 'cnn_session')]
        if len(rows)!=25: raise ValueError('Incomplete reused CNN scores')
        results.append(dict(dataset='original',channel='470',target='outcome',feature=feature,model='cnn_session',folds=rows,predictions=[]))

    def switch_suite(dataset, channel, a, x):
        y,h,g,ids,prev,pre,ip,ic = transitions(a,x)
        matrices={'behaviour':h,'previous_trace':scalar_blocks(prev),'current_pre':scalar_blocks(pre),
                  'both_traces':scalar_blocks(prev,pre),
                  'behaviour+previous_trace':np.column_stack([h,scalar_blocks(prev)]),
                  'behaviour+current_pre':np.column_stack([h,scalar_blocks(pre)]),
                  'behaviour+both_traces':np.column_stack([h,scalar_blocks(prev,pre)])}
        for feature,z in matrices.items():
            add(dataset,channel,'switch',feature,z,y,g,ids)
        for session in sorted(np.unique(g)):
            mask=g==session
            counts.append(dict(dataset=dataset,channel=channel,session=session,n_pairs=int(mask.sum()),
                               switches=int(y[mask].sum()),stays=int((1-y[mask]).sum())))
        # Manuscript-facing rewarded comparison, exact same preceding traces/cohort.
        mask=h[:,0]==1
        for target,labels in [('rewarded_switch',y),('rewarded_previous_preference',h[:,1])]:
            add(dataset,channel,target,'previous_trace',scalar_blocks(prev)[mask],labels[mask],g[mask],ids[mask])

    original_x = actions[[f's{i}' for i in range(200)]].to_numpy(float)
    switch_suite('original','470',actions,original_x)
    for region,channels in views.items():
        for channel,frame in channels.items():
            a,x = arrays(frame)
            y=a.outcome.eq('Win').to_numpy(int); g=a.session.to_numpy()
            ids=np.array([f'{s}:{r}' for s,r in zip(a.session,a.row_in_file)])
            add(region,channel,'outcome','samples100_198',scalar_blocks(x[:,100:198]),y,g,ids)
            if include_cnn:
                add(region,channel,'outcome','samples100_198',x[:,100:198],y,g,ids,'cnn_session')
            switch_suite(region,channel,a,x)

    folds, pred = [], []
    for r in results:
        meta={k:r[k] for k in ['dataset','channel','target','feature','model']}
        folds.extend({**v,**meta} for v in r['folds'])
        pred.extend({**v,**meta} for v in r['predictions'])
    f=pd.DataFrame(folds); f.to_csv(OUT/'folds.csv',index=False)
    pd.DataFrame(pred).to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'transition_counts.csv',index=False)
    keys=['dataset','channel','target','feature','model']
    # Average seeds first, then recordings equally.
    recording=f.groupby(keys+['session'],dropna=False)[['auc']].mean().reset_index()
    recording.to_csv(OUT/'recording_scores.csv',index=False)
    recording.groupby(keys).auc.agg(['mean','min','max','count']).reset_index().to_csv(OUT/'summary.csv',index=False)
    pairs=[]
    for (dataset,channel),sub in recording[recording.target.eq('switch')].groupby(['dataset','channel']):
        pivot=sub.pivot(index='session',columns='feature',values='auc')
        for session,row in pivot.iterrows():
            for feature in ['previous_trace','current_pre','both_traces']:
                pairs.append(dict(dataset=dataset,channel=channel,session=session,feature=feature,
                                  delta_auc=row['behaviour+'+feature]-row.behaviour))
    pd.DataFrame(pairs).to_csv(OUT/'incremental_gains.csv',index=False)
    atomic_json(OUT/'status.json',dict(state='complete',tasks=len(results),new_cnn_fits=150 if include_cnn else 0,
                                    note='New tasks descriptive. Grid and mouse grouping follow user clarification; absolute event timing remains unavailable.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-cnn',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1): main(args.include_cnn)
