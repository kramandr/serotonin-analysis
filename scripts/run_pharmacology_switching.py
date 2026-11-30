"""All-treatment switching benchmark; five models, five block-preserving inputs."""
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
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss,balanced_accuracy_score,accuracy_score,average_precision_score
from threadpoolctl import threadpool_limits
from src.pharmacology_decoding import CONDITIONS,load_views
from src.pharmacology_switching import FEATURES,MODELS,prepare,classical_scores,mlp_fold
from src.cnn_trial_signal import fit_fold,session_split,TrainingConfig
from scripts.run_cnn_inference import atomic_json

OUT=ROOT/'results/metrics/pharmacology_switching_v1'
OLD=ROOT/'results/metrics/saline_switch_cnn_v1'
STATE={}


def initialise():
    torch.set_num_threads(1);STATE['limits']=threadpool_limits(limits=1)
    views,_=load_views(ROOT);STATE['data']={key:prepare(frame) for key,frame in views.items()}


def metrics(y,score):
    score=np.asarray(score,dtype=np.float64)
    return dict(auc=float(roc_auc_score(y,score)),log_loss=float(log_loss(y,score,labels=[0,1])),brier=float(brier_score_loss(y,score)),
                balanced_accuracy=float(balanced_accuracy_score(y,score>=.5)),accuracy=float(accuracy_score(y,score>=.5)),average_precision=float(average_precision_score(y,score)))


def job_key(job):return '__'.join(str(v) for v in job)


def reuse_cnn(job,d):
    condition,region,channel,feature,model,adjusted=job
    if condition!='saline' or model!='cnn':return None
    path=(OLD/'cache/DLS__470__behaviour_only__with_behaviour.json') if feature=='behaviour_only' else OLD/'cache'/f'{region}__{channel}__{feature}__{"with_behaviour" if adjusted else "signal_only"}.json'
    source=json.loads(path.read_text());rows=[]
    for row in source:
        test=np.asarray(row['test_indices']);mouse=str(d['g'][test[0]])
        np.testing.assert_array_equal(test,np.flatnonzero(d['g']==mouse))
        np.testing.assert_array_equal(row['trial_ids'],d['ids'][test]);np.testing.assert_array_equal(row['labels'],d['y'][test])
        np.testing.assert_allclose(row['auc'],roc_auc_score(d['y'][test],row['scores']))
        fit,val,_=session_split(d['g'],mouse)
        rows.append(dict(mouse=mouse,seed=row['seed'],scores=row['scores'],labels=row['labels'],trial_ids=row['trial_ids'],
            n_test=len(test),positives=int(d['y'][test].sum()),fit_mice=sorted(np.unique(d['g'][fit]).tolist()),validation_mouse=str(d['g'][val[0]]),
            reused=True,**metrics(d['y'][test],row['scores'])))
    assert len(rows)==25 and len({(r['mouse'],r['seed']) for r in rows})==25
    return rows


def execute(job):
    condition,region,channel,feature,model,adjusted=job;d=STATE['data'][condition,region,channel]
    y,g,ids=d['y'],d['g'],d['ids'];blocks=() if feature=='behaviour_only' else d['blocks'][feature]
    h=d['h'].astype(np.float32) if adjusted else np.empty((len(y),0),np.float32)
    path=OUT/'cache'/(job_key(job)+'.json');rows=json.loads(path.read_text()) if path.exists() else []
    if not rows:
        reuse=reuse_cnn(job,d)
        if reuse is not None:atomic_json(path,reuse);return job_key(job)
    done={(r['mouse'],r['seed']) for r in rows};neural=model in ['mlp','cnn']
    for seed in range(5) if neural else [0]:
        for mouse in sorted(np.unique(g)):
            if (mouse,seed) in done:continue
            test=np.flatnonzero(g==mouse)
            if neural:
                result=(fit_fold if model=='cnn' else mlp_fold)(blocks,h,y,g,mouse,seed,TrainingConfig())
                np.testing.assert_array_equal(result['test_indices'],test);score=np.asarray(result['scores'],dtype=np.float64)
                fit,val,_=session_split(g,mouse);fit_mice=sorted(np.unique(g[fit]).tolist());validation_mouse=str(g[val[0]])
                training={k:v for k,v in result.items() if k not in ['scores','test_indices','auc','fit_sessions','validation_session']}
            else:
                fit=np.flatnonzero(g!=mouse);score=classical_scores(model,blocks,h,y,fit,test)
                fit_mice=sorted(np.unique(g[fit]).tolist());validation_mouse=None;training={}
            rows.append(dict(mouse=str(mouse),seed=seed,scores=score.tolist(),labels=y[test].tolist(),trial_ids=ids[test].tolist(),n_test=len(test),
                positives=int(y[test].sum()),fit_mice=fit_mice,validation_mouse=validation_mouse,reused=False,**metrics(y[test],score),**training))
            atomic_json(path,rows)
    return job_key(job)


def main(workers):
    old_manifest=json.loads((OLD/'manifest.json').read_text())
    for source,digest in old_manifest['source_sha256'].items():assert hashlib.sha256((ROOT/source).read_bytes()).hexdigest()==digest,source
    assert old_manifest['versions']==dict(numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__)
    views,inventory=load_views(ROOT);data={key:prepare(frame) for key,frame in views.items()}
    for condition in CONDITIONS:
        reference=data[condition,'DLS','470']
        for (c,r,ch),d in data.items():
            if c==condition:
                for field in ['y','h','g','ids']:np.testing.assert_array_equal(reference[field],d[field])
    OUT.mkdir(exist_ok=True);(OUT/'cache').mkdir(exist_ok=True)
    sources=[Path(__file__),ROOT/'src/pharmacology_switching.py',ROOT/'src/pharmacology_decoding.py',ROOT/'src/cnn_trial_signal.py',
        ROOT/'src/operator_model.py',ROOT/'src/decoding.py',ROOT/'src/features.py',OLD/'manifest.json']+[ROOT/p for p in inventory.source_file]
    sources+=list((OLD/'cache').glob('*.json'))
    manifest=dict(protocol='pharmacology-switching-v1',target='Trial t+1 complete-choice departure=1 versus repeat=0 from trial t inputs',models=MODELS,
        features=FEATURES,conditions=CONDITIONS,seeds=list(range(5)),training=TrainingConfig().__dict__,
        behaviour=['trial t Win/Loss','trial t choice matches pre-session empirically assessed trained preference'],
        representation='Each block represented separately. Mean per block; PCA20 separately per block then scaled logistic; 14 summaries per block for boosting; MLP84-unit encoder per block and late fusion; existing shared CNN encoder called separately and late fusion. History enters final feature/head only. No temporal concatenation.',
        comparison='Mean/PCA behaviour reference is the same scaled C1 logistic. Boosting has its own behaviour-only reference. MLP behaviour head has 84 units; CNN head 20. Classical fits four mice, neural fits three plus cyclic validation mouse. All equivalent inputs/outcomes/splits; no tuning. MLP retains partial batches. Two-block PCA differs from older joint-PCA historical run.',
        scope='All 436/494/381 transitions, not verified prospective cutoffs. Observed descriptive comparison without null inference. Same five mice across doses; separate treatment fits. Existing saline CNN fits reused after source/input/split checks. No operator training.',
        versions=old_manifest['versions'],source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Manifest mismatch'
    atomic_json(mp,manifest)
    jobs=[(c,'DLS','470','behaviour_only',model,True) for c in CONDITIONS for model in ['mean_only','hgb_summary','mlp','cnn']]
    jobs += [(c,r,ch,feature,model,adjusted) for c,r,ch in data for feature in FEATURES for model in MODELS for adjusted in [False,True]]
    counts=[]
    for (c,r,ch),d in data.items():
        for mouse in np.unique(d['g']):
            mask=d['g']==mouse;counts.append(dict(condition=c,region=r,channel=ch,mouse=mouse,n=len(d['y'][mask]),switches=int(d['y'][mask].sum())))
    pd.DataFrame(counts).to_csv(OUT/'cohort_counts.csv',index=False)
    lock=OUT/'run.lock'
    with lock.open('x') as f:json.dump(dict(pid=os.getpid()),f)
    try:
        with ProcessPoolExecutor(max_workers=workers,initializer=initialise) as pool:
            active={pool.submit(execute,job):job for job in jobs};completed=0
            while active:
                finished,_=wait(active,timeout=15,return_when=FIRST_COMPLETED)
                for future in finished:
                    key=future.result();active.pop(future);completed+=1
                    print(f'Completed {completed}/{len(jobs)}: {key}',flush=True)
                atomic_json(OUT/'run.json',dict(state='running',pid=os.getpid(),workers=workers,completed_tasks=completed,requested_tasks=len(jobs)))
        publish(data)
        atomic_json(OUT/'run.json',dict(state='complete',completed_tasks=len(jobs),requested_tasks=len(jobs)))
    except BaseException as e:atomic_json(OUT/'run.json',dict(state='failed',error=repr(e)));raise
    finally:lock.unlink(missing_ok=True)


def publish(data):
    folds,predictions=[],[];new=reused=0
    prediction_path=OUT/'predictions.pending.csv';prediction_path.write_text('');first=True
    metric_names=list(metrics(np.array([0,1]),np.array([.2,.8])))
    for (condition,region,channel),d in data.items():
        for feature in ['behaviour_only']+FEATURES:
            for model in MODELS:
                for adjusted in [True] if feature=='behaviour_only' else [False,True]:
                    job=(condition,region,channel,feature,model,adjusted)
                    source=(condition,'DLS','470',feature,'mean_only' if model=='logreg_raw' else model,True) if feature=='behaviour_only' else job
                    path=OUT/'cache'/(job_key(source)+'.json');rows=json.loads(path.read_text())
                    expected={(m,s) for m in np.unique(d['g']) for s in (range(5) if model in ['cnn','mlp'] else [0])}
                    assert len(rows)==len(expected) and {(r['mouse'],r['seed']) for r in rows}==expected
                    for row in rows:
                        test=d['g']==row['mouse'];score=np.asarray(row['scores'],dtype=np.float64)
                        np.testing.assert_array_equal(row['trial_ids'],d['ids'][test]);np.testing.assert_array_equal(row['labels'],d['y'][test])
                        check=metrics(d['y'][test],score)
                        for key in metric_names:np.testing.assert_allclose(check[key],row[key],atol=1e-12)
                        assert row['mouse'] not in row['fit_mice'] and row['mouse']!=row['validation_mouse']
                        meta=dict(condition=condition,region=region,channel=channel,feature=feature,model=model,with_behaviour=adjusted)
                        folds.append({**{k:v for k,v in row.items() if k not in ['scores','labels','trial_ids']},**meta})
                        predictions.extend(dict(**meta,mouse=row['mouse'],seed=row['seed'],trial_id=i,label=int(v),score=float(s)) for i,v,s in zip(d['ids'][test],d['y'][test],score))
        pd.DataFrame(predictions).to_csv(prediction_path,mode='a',header=first,index=False);first=False;predictions=[]
    for path in (OUT/'cache').glob('*.json'):
        for row in json.loads(path.read_text()):
            if row['reused']:reused+=1
            else:new+=1
    f=pd.DataFrame(folds);f.to_csv(OUT/'folds.csv',index=False);prediction_path.replace(OUT/'predictions.csv')
    keys=['condition','region','channel','feature','model','with_behaviour']
    m=f.groupby(keys+['mouse'])[metric_names].mean().reset_index();m.to_csv(OUT/'mouse_scores.csv',index=False)
    m.groupby(keys)[metric_names].mean().reset_index().to_csv(OUT/'summary.csv',index=False)
    baseline=m[m.feature.eq('behaviour_only')].set_index(['condition','region','channel','model','mouse'])
    gains=[]
    for row in m[m.with_behaviour&m.feature.isin(FEATURES)].itertuples():
        b=baseline.loc[(row.condition,row.region,row.channel,row.model,row.mouse)]
        gains.append(dict(condition=row.condition,region=row.region,channel=row.channel,model=row.model,feature=row.feature,mouse=row.mouse,
            delta_auc=row.auc-b.auc,log_loss_improvement=b.log_loss-row.log_loss,brier_improvement=b.brier-row.brier))
    pd.DataFrame(gains).to_csv(OUT/'incremental_gains.csv',index=False)
    atomic_json(OUT/'status.json',dict(state='complete',new_fits=new,reused_fits=reused,verified_exported_folds=len(f),tasks=912))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();torch.set_num_threads(1)
    with threadpool_limits(limits=1):main(args.workers)
