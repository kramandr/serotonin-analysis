"""Fixed five-model pre/post outcome benchmark across three treatments.

Saline CNN predictions reused after source/environment/trial/score verification.
No operator fitting, treatment pooling, null tests or test-set model selection.
"""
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
from sklearn.metrics import roc_auc_score,log_loss,accuracy_score
from threadpoolctl import threadpool_limits
from src.pharmacology_decoding import CONDITIONS,load_views,outcome_arrays
from src.data import TIME
from src.decoding import make_models,represent
from src.deep_baselines import CNNClassifier,MLPClassifier,train_eval_fold
from src.cnn_trial_signal import session_split
from scripts.run_cnn_inference import atomic_json

OUT=ROOT/'results/metrics/pharmacology_winloss_v1'
MODELS=['mean_only','logreg_raw','hgb_summary','mlp_session','cnn_session']
STATE={}


def initialise():
    torch.set_num_threads(1);STATE['limits']=threadpool_limits(limits=1)
    STATE['views'],_=load_views(ROOT)


def reuse_saline(region,channel,window,a,y,g,ids):
    if window=='pre':path=ROOT/'results/metrics/saline_cnn_prepost_v1/cache'/f'{region}__{channel}__pre.json'
    else:path=ROOT/'results/metrics/presentation_experiments_v1/cache'/f'{region}__{channel}__outcome__samples100_198__cnn_session.json'
    saved=json.loads(path.read_text());rows=[]
    for fold in saved['folds']:
        session=fold['session'];seed=fold['seed']
        test=np.flatnonzero(a.recording.eq(session))
        pred=[r for r in saved['predictions'] if r['session']==session and r['seed']==seed]
        np.testing.assert_array_equal([r['trial_id'] for r in pred],ids[test])
        np.testing.assert_array_equal([r['label'] for r in pred],y[test])
        score=np.array([r['score'] for r in pred]);np.testing.assert_allclose(roc_auc_score(y[test],score),fold['auc'],atol=1e-12)
        mouse=str(g[test[0]]);fit,val,expected=session_split(g,mouse);np.testing.assert_array_equal(test,expected)
        rows.append(dict(mouse=mouse,seed=seed,auc=float(fold['auc']),log_loss=log_loss(y[test],score),
            scores=score.tolist(),labels=y[test].tolist(),trial_ids=ids[test].tolist(),n_test=len(test),wins=int(y[test].sum()),
            fit_mice=sorted(np.unique(g[fit]).tolist()),validation_mouse=str(g[val[0]]),reused=True))
    assert len(rows)==25 and len({(r['mouse'],r['seed']) for r in rows})==25
    return rows


def execute(job):
    condition,region,channel,window,model=job
    a,x,y,g,ids=outcome_arrays(STATE['views'][condition,region,channel],window)
    key='__'.join(job);path=OUT/'cache'/f'{key}.json'
    rows=json.loads(path.read_text()) if path.exists() else []
    if condition=='saline' and model=='cnn_session' and not rows:
        rows=reuse_saline(region,channel,window,a,y,g,ids);atomic_json(path,rows)
    done={(r['mouse'],r['seed']) for r in rows}
    neural=model.endswith('_session')
    for seed in range(5) if neural else [0]:
        for mouse in sorted(np.unique(g)):
            if (mouse,seed) in done:continue
            test=g==mouse
            if neural:
                build=(lambda:CNNClassifier()) if model=='cnn_session' else (lambda:MLPClassifier(98))
                auc,score=train_eval_fold(build,x,y,g,mouse,epochs=60,seed=seed,validation='session')
                fit,val,_=session_split(g,mouse);fit_mice=sorted(np.unique(g[fit]).tolist());validation_mouse=str(g[val[0]])
            else:
                estimator,representation=make_models()[model];z=represent(x,representation)
                estimator=clone(estimator).fit(z[~test],y[~test]);score=estimator.predict_proba(z[test])[:,1]
                auc=roc_auc_score(y[test],score);fit_mice=sorted(np.unique(g[~test]).tolist());validation_mouse=None
            rows.append(dict(mouse=str(mouse),seed=seed,auc=float(auc),log_loss=log_loss(y[test],score),
                scores=score.tolist(),labels=y[test].tolist(),trial_ids=ids[test].tolist(),n_test=int(test.sum()),wins=int(y[test].sum()),
                fit_mice=fit_mice,validation_mouse=validation_mouse,reused=False))
            atomic_json(path,rows)
    return key


def verify_sources():
    for relative,key in [('results/metrics/presentation_experiments_v1/manifest.json','source_sha256'),
                         ('results/metrics/saline_cnn_prepost_v1/manifest.json','sha256')]:
        manifest=json.loads((ROOT/relative).read_text())
        for source,digest in manifest[key].items():
            if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:raise ValueError(f'Saline reuse source changed: {source}')
        assert manifest['versions']==dict(numpy=np.__version__,sklearn=sklearn.__version__,torch=torch.__version__)


def main(workers,audit_only):
    verify_sources();views,inventory=load_views(ROOT)
    OUT.mkdir(exist_ok=True);(OUT/'cache').mkdir(exist_ok=True)
    jobs=[(condition,region,channel,window,model) for condition,region,channel in views for window in ['pre','post'] for model in MODELS]
    sources=[Path(__file__),ROOT/'src/pharmacology_decoding.py',ROOT/'src/data.py',ROOT/'src/decoding.py',ROOT/'src/features.py',
             ROOT/'src/deep_baselines.py',ROOT/'src/operator_model.py',ROOT/'src/cnn_trial_signal.py',
             ROOT/'data/processed/research_foundation_v1/source_inventory.csv']+[ROOT/p for p in inventory.source_file]
    sources += [ROOT/'results/metrics/saline_cnn_prepost_v1/manifest.json',ROOT/'results/metrics/presentation_experiments_v1/manifest.json']
    sources += list((ROOT/'results/metrics/saline_cnn_prepost_v1/cache').glob('*__pre.json'))
    sources += list((ROOT/'results/metrics/presentation_experiments_v1/cache').glob('D*__outcome__samples100_198__cnn_session.json'))
    manifest=dict(protocol='pharmacology-winloss-v1',target='Win=1, Loss=0 on the same Action',conditions=CONDITIONS,
        models=MODELS,classical_parameters={k:str(v[0]) for k,v in make_models().items()},neural_seeds=list(range(5)),epochs=60,
        pre_indices=[0,98],post_indices=[100,198],pre_seconds=TIME[:98][[0,-1]].tolist(),post_seconds=TIME[100:198][[0,-1]].tolist(),
        validation='Each treatment/region/channel fitted separately. Same filename mouse held out in every treatment. Neural: three fitting mice, next cyclic mouse validates, fifth tests. Classical: four fitting mice, fifth tests. Training-only scaling/PCA. No retuning.',
        identity='Same filename mouse IDs and raw time grid per user clarification; applies across dose sessions. Never pool sessions across treatments in fitting.',
        interpretation='Observed descriptive AUROCs and paired mouse dose differences only, not a formal drug-effect test or serotonin specificity. Outcome labels, not collection. No operator training. No new nulls.',
        versions=dict(numpy=np.__version__,sklearn=sklearn.__version__,torch=torch.__version__),
        source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Manifest mismatch'
    atomic_json(mp,manifest)
    counts=[]
    for (condition,region,channel),events in views.items():
        a,_,y,g,ids=outcome_arrays(events,'post')
        for mouse in sorted(np.unique(g)):
            mask=g==mouse;counts.append(dict(condition=condition,region=region,channel=channel,mouse=mouse,
                n_trials=int(mask.sum()),wins=int(y[mask].sum()),losses=int((1-y[mask]).sum())))
    counts=pd.DataFrame(counts);counts.to_csv(OUT/'cohort_counts.csv',index=False)
    inventory.to_csv(OUT/'included_source_inventory.csv',index=False)
    print(counts[counts.region.eq('DLS')&counts.channel.eq('470')].to_string(index=False),flush=True)
    if audit_only:return
    lock=OUT/'run.lock'
    with lock.open('x') as handle:json.dump(dict(pid=os.getpid()),handle)
    atomic_json(OUT/'run.json',dict(state='running',pid=os.getpid(),workers=workers,requested_tasks=len(jobs)))
    try:
        with ProcessPoolExecutor(max_workers=workers,initializer=initialise) as pool:
            active={pool.submit(execute,job):job for job in jobs};completed=0
            while active:
                finished,_=wait(active,timeout=15,return_when=FIRST_COMPLETED)
                for future in finished:
                    key=future.result();active.pop(future);completed+=1
                    print(f'Completed {completed}/{len(jobs)}: {key}',flush=True)
                atomic_json(OUT/'run.json',dict(state='running',pid=os.getpid(),workers=workers,completed_tasks=completed,requested_tasks=len(jobs)))
        publish(views,jobs)
        atomic_json(OUT/'run.json',dict(state='complete',completed_tasks=len(jobs),requested_tasks=len(jobs)))
    except BaseException as error:
        atomic_json(OUT/'run.json',dict(state='failed',error=repr(error)));raise
    finally:lock.unlink(missing_ok=True)


def publish(views,jobs):
    folds,predictions=[],[]
    reused,new=0,0
    for job in jobs:
        condition,region,channel,window,model=job
        a,x,y,g,ids=outcome_arrays(views[condition,region,channel],window)
        rows=json.loads((OUT/'cache'/('__'.join(job)+'.json')).read_text())
        expected={(m,s) for m in np.unique(g) for s in (range(5) if model.endswith('_session') else [0])}
        assert len(rows)==len(expected) and {(r['mouse'],r['seed']) for r in rows}==expected
        for row in rows:
            mask=g==row['mouse'];score=np.asarray(row['scores'])
            np.testing.assert_array_equal(row['trial_ids'],ids[mask]);np.testing.assert_array_equal(row['labels'],y[mask])
            np.testing.assert_allclose(roc_auc_score(y[mask],score),row['auc'],atol=1e-12)
            np.testing.assert_allclose(log_loss(y[mask],score),row['log_loss'],atol=1e-12)
            assert row['mouse'] not in row['fit_mice'] and row['mouse']!=row['validation_mouse']
            meta=dict(condition=condition,region=region,channel=channel,window=window,model=model)
            folds.append({**{k:v for k,v in row.items() if k not in ['scores','labels','trial_ids']},**meta})
            predictions.extend(dict(**meta,mouse=row['mouse'],seed=row['seed'],trial_id=i,label=int(v),score=float(s)) for i,v,s in zip(ids[mask],y[mask],score))
            if row['reused']:reused+=1
            else:new+=1
    f=pd.DataFrame(folds);f.to_csv(OUT/'folds.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'predictions.csv',index=False)
    keys=['condition','region','channel','window','model']
    m=f.groupby(keys+['mouse'])[['auc','log_loss']].mean().reset_index();m.to_csv(OUT/'mouse_scores.csv',index=False)
    m.groupby(keys).auc.agg(['mean','min','max','count']).reset_index().to_csv(OUT/'summary.csv',index=False)
    doses=m.pivot(index=['region','channel','window','model','mouse'],columns='condition',values='auc').reset_index()
    assert not doses[['saline','cit5','cit10']].isna().any().any()
    doses['cit5_minus_saline']=doses.cit5-doses.saline;doses['cit10_minus_saline']=doses.cit10-doses.saline
    doses.to_csv(OUT/'paired_dose_differences.csv',index=False)
    prepost=m.pivot(index=['condition','region','channel','model','mouse'],columns='window',values='auc').reset_index()
    prepost['post_minus_pre']=prepost.post-prepost.pre;prepost.to_csv(OUT/'paired_prepost_differences.csv',index=False)
    atomic_json(OUT/'status.json',dict(state='complete',tasks=len(jobs),new_fits=new,reused_saline_cnn_fits=reused,verified_fold_scores=len(f)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=4);parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args()
    if not 1<=args.workers<=4:parser.error('Use 1 to 4 workers')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):main(args.workers,args.audit_only)
