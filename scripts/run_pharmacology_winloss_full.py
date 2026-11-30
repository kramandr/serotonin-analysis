"""Full 200-sample same-Action outcome benchmark; pre/post fits stay frozen."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.base import clone
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from src.pharmacology_decoding import CONDITIONS,load_views,outcome_arrays
from src.data import TIME
from src.decoding import make_models,represent
from src.deep_baselines import CNNClassifier,MLPClassifier,train_eval_fold
from src.cnn_trial_signal import session_split
from scripts.run_cnn_inference import atomic_json

OUT=ROOT/'results/metrics/pharmacology_winloss_full_v1'
PRIOR=ROOT/'results/metrics/pharmacology_winloss_v1'
MODELS=['mean_only','logreg_raw','hgb_summary','mlp_session','cnn_session']
STATE={}


def full_arrays(events):
    a,_,y,g,ids=outcome_arrays(events,'post')
    x=np.stack(a.signal)
    if x.shape!=(len(a),200) or not np.isfinite(x).all():raise ValueError('Full Action must contain exactly 200 real samples')
    return a,x,y,g,ids


def initialise():
    torch.set_num_threads(1);STATE['limits']=threadpool_limits(limits=1)
    STATE['views'],_=load_views(ROOT)


def execute(job):
    condition,region,channel,model=job
    _,x,y,g,ids=full_arrays(STATE['views'][condition,region,channel])
    path=OUT/'cache'/('__'.join(job)+'.json')
    rows=json.loads(path.read_text()) if path.exists() else []
    done={(r['mouse'],r['seed']) for r in rows}
    neural=model.endswith('_session')
    z=None if neural else represent(x,make_models()[model][1])
    for seed in range(5) if neural else [0]:
        for mouse in sorted(np.unique(g)):
            if (mouse,seed) in done:continue
            test=g==mouse
            if neural:
                build=(lambda:CNNClassifier()) if model=='cnn_session' else (lambda:MLPClassifier(200))
                auc,score=train_eval_fold(build,x,y,g,mouse,epochs=60,seed=seed,validation='session')
                fit,val,_=session_split(g,mouse)
                fit_mice=sorted(np.unique(g[fit]).tolist());validation_mouse=str(g[val[0]])
            else:
                estimator=clone(make_models()[model][0]).fit(z[~test],y[~test])
                score=estimator.predict_proba(z[test])[:,1];auc=roc_auc_score(y[test],score)
                fit_mice=sorted(np.unique(g[~test]).tolist());validation_mouse=None
            score=np.asarray(score,dtype=np.float64)
            rows.append(dict(mouse=str(mouse),seed=seed,auc=float(auc),log_loss=log_loss(y[test],score),
                scores=score.tolist(),labels=y[test].tolist(),trial_ids=ids[test].tolist(),n_test=int(test.sum()),wins=int(y[test].sum()),
                fit_mice=fit_mice,validation_mouse=validation_mouse))
            atomic_json(path,rows)
    return '__'.join(job)


def main(workers):
    prior_manifest=json.loads((PRIOR/'manifest.json').read_text())
    for source,digest in prior_manifest['source_sha256'].items():assert hashlib.sha256((ROOT/source).read_bytes()).hexdigest()==digest,source
    assert prior_manifest['versions']==dict(numpy=np.__version__,sklearn=sklearn.__version__,torch=torch.__version__)
    views,inventory=load_views(ROOT)
    OUT.mkdir(exist_ok=True);(OUT/'cache').mkdir(exist_ok=True)
    sources=[Path(__file__),ROOT/'src/pharmacology_decoding.py',ROOT/'src/data.py',ROOT/'src/decoding.py',ROOT/'src/features.py',
             ROOT/'src/deep_baselines.py',ROOT/'src/operator_model.py',ROOT/'src/cnn_trial_signal.py',
             PRIOR/'manifest.json',PRIOR/'mouse_scores.csv',PRIOR/'folds.csv',PRIOR/'predictions.csv']+[ROOT/p for p in inventory.source_file]
    manifest=dict(protocol='pharmacology-winloss-full-v1',target='Same Action Win=1, Loss=0',models=MODELS,conditions=CONDITIONS,
        full_indices=[0,200],full_seconds=TIME[:200][[0,-1]].tolist(),
        training='Identical frozen pre/post protocol: classical four fitting mice; neural three fitting mice, next cyclic mouse validates, fifth tests. Neural seeds 0-4, 60 epochs, unchanged optimizer/stopping/normalization. PCA retains 20 components; MLP input dimension necessarily expands 98 to 200, hidden width 84 unchanged; CNN adaptive pool and parameter count unchanged.',
        scope='Same 200-sample continuous Action snippet, not concatenated snippets from different trials. No operator models or nulls. Descriptive window/treatment comparisons. Full contains pre and post and four samples absent from the historical pre/post windows.',
        versions=prior_manifest['versions'],source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Manifest mismatch'
    atomic_json(mp,manifest)
    jobs=[(c,r,ch,m) for c,r,ch in views for m in MODELS]
    lock=OUT/'run.lock'
    with lock.open('x') as handle:json.dump(dict(pid=os.getpid()),handle)
    atomic_json(OUT/'run.json',dict(state='running',pid=os.getpid(),workers=workers,requested_tasks=len(jobs)))
    try:
        with ProcessPoolExecutor(max_workers=workers,initializer=initialise) as pool:
            active={pool.submit(execute,job):job for job in jobs};completed=0
            while active:
                finished,_=wait(active,timeout=15,return_when=FIRST_COMPLETED)
                for future in finished:
                    key=future.result();active.pop(future);completed+=1;print(f'Completed {completed}/{len(jobs)}: {key}',flush=True)
                atomic_json(OUT/'run.json',dict(state='running',pid=os.getpid(),workers=workers,completed_tasks=completed,requested_tasks=len(jobs)))
        publish(views,jobs)
        atomic_json(OUT/'run.json',dict(state='complete',completed_tasks=len(jobs),requested_tasks=len(jobs)))
    except BaseException as error:
        atomic_json(OUT/'run.json',dict(state='failed',error=repr(error)));raise
    finally:lock.unlink(missing_ok=True)


def publish(views,jobs):
    folds,predictions=[],[]
    for job in jobs:
        condition,region,channel,model=job
        a,x,y,g,ids=full_arrays(views[condition,region,channel])
        rows=json.loads((OUT/'cache'/('__'.join(job)+'.json')).read_text())
        expected={(m,s) for m in np.unique(g) for s in (range(5) if model.endswith('_session') else [0])}
        assert len(rows)==len(expected) and {(r['mouse'],r['seed']) for r in rows}==expected
        for row in rows:
            mask=g==row['mouse'];score=np.asarray(row['scores'],dtype=np.float64)
            np.testing.assert_array_equal(row['trial_ids'],ids[mask]);np.testing.assert_array_equal(row['labels'],y[mask])
            np.testing.assert_allclose(roc_auc_score(y[mask],score),row['auc'],atol=1e-12)
            np.testing.assert_allclose(log_loss(y[mask],score),row['log_loss'],atol=1e-12)
            assert row['mouse'] not in row['fit_mice'] and row['mouse']!=row['validation_mouse']
            meta=dict(condition=condition,region=region,channel=channel,window='full',model=model)
            folds.append({**{k:v for k,v in row.items() if k not in ['scores','labels','trial_ids']},**meta})
            predictions.extend(dict(**meta,mouse=row['mouse'],seed=row['seed'],trial_id=i,label=int(v),score=float(s)) for i,v,s in zip(ids[mask],y[mask],score))
    f=pd.DataFrame(folds);f.to_csv(OUT/'folds.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'predictions.csv',index=False)
    keys=['condition','region','channel','window','model']
    m=f.groupby(keys+['mouse'])[['auc','log_loss']].mean().reset_index();m.to_csv(OUT/'mouse_scores.csv',index=False)
    m.groupby(keys).auc.agg(['mean','min','max','count']).reset_index().to_csv(OUT/'summary.csv',index=False)
    prior=pd.read_csv(PRIOR/'mouse_scores.csv',dtype={'mouse':str})
    combined=pd.concat([prior,m],ignore_index=True);combined.to_csv(OUT/'all_windows_mouse_scores.csv',index=False)
    paired=combined.pivot(index=['condition','region','channel','model','mouse'],columns='window',values=['auc','log_loss'])
    assert not paired.isna().any().any()
    out=paired.index.to_frame(index=False)
    for window in ['pre','post','full']:
        out[f'{window}_auc']=paired['auc',window].to_numpy();out[f'{window}_log_loss']=paired['log_loss',window].to_numpy()
    out['full_minus_pre_auc']=out.full_auc-out.pre_auc;out['full_minus_post_auc']=out.full_auc-out.post_auc
    out['full_vs_post_log_loss_improvement']=out.post_log_loss-out.full_log_loss
    out.to_csv(OUT/'paired_window_comparisons.csv',index=False)
    atomic_json(OUT/'status.json',dict(state='complete',tasks=len(jobs),new_fits=len(f),verified_fold_scores=len(f),n_samples=200))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.workers<=4:parser.error('Use 1 to 4 workers')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):main(args.workers)
