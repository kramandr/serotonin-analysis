"""Saline switch/stay CNN: explicit trial index and separate trace encodings.

No raw temporal concatenation. Fixed observed comparison; no null inference.
Each task owns a resumable fit cache; only the supervisor publishes tables.
"""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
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
from sklearn.metrics import roc_auc_score,log_loss,accuracy_score,brier_score_loss
from threadpoolctl import threadpool_limits
from src.cnn_trial_signal import fit_fold,session_split,TrainingConfig
from src.data import TIME
from scripts.run_presentation_experiments import saline_views,arrays,transitions,logistic
from scripts.run_cnn_inference import atomic_json

OUT=ROOT/'results/metrics/saline_switch_cnn_v1'
FEATURES=['previous_pre','previous_post','previous_full','current_pre','previous_full+current_pre']
STATE={}


def prepare(events):
    a,x=arrays(events)
    y,h,g,ids,previous,current_pre,ip,ic=transitions(a,x)
    blocks={'previous_pre':(previous[:,:98],),'previous_post':(previous[:,100:198],),
            'previous_full':(previous,),'current_pre':(current_pre,),
            'previous_full+current_pre':(previous,current_pre)}
    assert TIME[97]<0 and TIME[100]>0
    return dict(y=y,h=h,g=g,ids=ids,blocks=blocks,previous=ip,current=ic,actions=a)


def initialise():
    torch.set_num_threads(1)
    STATE['limits']=threadpool_limits(limits=1)
    views,_=saline_views()
    STATE['datasets']={(region,channel):prepare(frame) for region,channels in views.items() for channel,frame in channels.items()}


def run_job(job):
    region,channel,feature,adjusted=job
    data=STATE['datasets'][region,channel]
    y,h,g,ids=[data[k] for k in ['y','h','g','ids']]
    blocks=() if feature=='behaviour_only' else data['blocks'][feature]
    history=h.astype(np.float32) if adjusted else np.empty((len(y),0),np.float32)
    key='__'.join([region,channel,feature,'with_behaviour' if adjusted else 'signal_only'])
    path=OUT/'cache'/f'{key}.json'
    rows=json.loads(path.read_text()) if path.exists() else []
    done={(r['session'],r['seed']) for r in rows}
    for seed in range(5):
        for session in sorted(np.unique(g)):
            if (session,seed) in done:continue
            result=fit_fold(blocks,history,y,g,session,seed,TrainingConfig())
            fit,val,test=session_split(g,session)
            score=np.asarray(result['scores'])
            np.testing.assert_array_equal(result['test_indices'],test)
            np.testing.assert_allclose(result['auc'],roc_auc_score(y[test],score))
            rows.append(dict(region=region,channel=channel,feature=feature,with_behaviour=adjusted,
                session=str(session),seed=seed,n_test=len(test),switches=int(y[test].sum()),
                log_loss=log_loss(y[test],score,labels=[0,1]),accuracy=accuracy_score(y[test],score>=.5),
                brier=brier_score_loss(y[test],score),
                prevalence_log_loss=log_loss(y[test],np.full(len(test),y[fit].mean()),labels=[0,1]),
                training_majority_accuracy=float(np.mean(y[test]==int(y[fit].mean()>=.5))),
                labels=y[test].tolist(),trial_ids=ids[test].tolist(),**result))
            atomic_json(path,rows)
    return key


def main(workers):
    OUT.mkdir(exist_ok=True);(OUT/'cache').mkdir(exist_ok=True)
    views,inventory=saline_views()
    datasets={(r,c):prepare(f) for r,v in views.items() for c,f in v.items()}
    # Reuse the neural behaviour-only fit only if all actual inputs/labels/IDs match.
    reference=datasets['DLS','470']
    for data in datasets.values():
        for field in ['y','h','g','ids']:np.testing.assert_array_equal(reference[field],data[field])
    sources=[Path(__file__),ROOT/'src/cnn_trial_signal.py',ROOT/'src/operator_model.py',
             ROOT/'scripts/run_presentation_experiments.py',ROOT/'src/data.py']+[ROOT/p for p in inventory.source_file]
    manifest=dict(protocol='saline-switch-cnn-v1',target='switch=1 if target Action choice differs from previous complete wheel-by-rotation choice; stay=0',
        features={'previous_pre':'trial t-1 samples 0:98, -5 to -0.140 s',
                  'previous_post':'trial t-1 samples 100:198, +0.010 to +4.870 s',
                  'previous_full':'trial t-1 samples 0:200, -5 to +4.970 s',
                  'current_pre':'target trial t samples 0:100, -5 to -0.040 s',
                  'previous_full+current_pre':'two separate blocks, never joined along time'},
        architecture='Existing TrialCNN: same encoder called separately per trace, shared weights, late fusion of flattened encoded features. Optional two behavioural bits enter only the final head. Behaviour-only model uses the same 20-unit head without encoder.',
        behaviour=['previous reward','previous complete choice matches previous preferred_option'],
        training=TrainingConfig().__dict__,seeds=list(range(5)),
        validation='Whole-mouse outer test, next sorted mouse validates, remaining three fit. Scaling per block on fitting data only. Identical split and cohort across channels/features. No tuning.',
        grouping='User-confirmed filename mouse identity and original time grid. One saline recording per mouse/region, five mice; regions are paired views of same mice.',
        scope='Observed exploratory fits only. Previous snippets may overlap target Action; no verified prospective claim. No nulls or formal population intervals. Compare added-signal gains with matched neural behaviour baseline; historical logistic fits four mice.',
        source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        versions=dict(numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__))
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Manifest mismatch'
    atomic_json(mp,manifest)
    lock=OUT/'run.lock'
    with lock.open('x') as f:json.dump(dict(pid=os.getpid()),f)
    jobs=[('DLS','470','behaviour_only',True)]
    jobs += [(r,c,feature,adjusted) for r,c in datasets for feature in FEATURES for adjusted in [False,True]]
    atomic_json(OUT/'run.json',dict(state='running',pid=os.getpid(),workers=workers,requested_tasks=len(jobs)))
    try:
        with ProcessPoolExecutor(max_workers=workers,initializer=initialise) as pool:
            pending={pool.submit(run_job,job):job for job in jobs}
            completed=0
            while pending:
                finished,_=wait(pending,timeout=15,return_when=FIRST_COMPLETED)
                for future in finished:
                    key=future.result();pending.pop(future);completed+=1
                    print(f'Completed {completed}/{len(jobs)}: {key}',flush=True)
                atomic_json(OUT/'run.json',dict(state='running',pid=os.getpid(),workers=workers,completed_tasks=completed,requested_tasks=len(jobs)))
        publish(datasets)
        atomic_json(OUT/'run.json',dict(state='complete',completed_tasks=len(jobs),requested_tasks=len(jobs)))
    except BaseException as error:
        atomic_json(OUT/'run.json',dict(state='failed',error=repr(error)));raise
    finally:lock.unlink(missing_ok=True)


def publish(datasets):
    folds,predictions,cohorts,strata=[],[],[],[]
    baseline=json.loads((OUT/'cache/DLS__470__behaviour_only__with_behaviour.json').read_text())
    for (region,channel),d in datasets.items():
        for session in np.unique(d['g']):
            fit,val,test=session_split(d['g'],session)
            cohorts.append(dict(region=region,channel=channel,session=session,n_pairs=len(test),switches=int(d['y'][test].sum()),stays=int((1-d['y'][test]).sum())))
            for reward in [0,1]:
                for preferred in [0,1]:
                    mask=(d['g']==session)&(d['h'][:,0]==reward)&(d['h'][:,1]==preferred)
                    strata.append(dict(region=region,channel=channel,session=session,previous_reward=reward,
                        previous_preferred=preferred,n=int(mask.sum()),switches=int(d['y'][mask].sum())))
            # Fit-size matched classical reference; validation mouse is excluded.
            estimator=logistic().fit(d['h'][fit],d['y'][fit]);score=estimator.predict_proba(d['h'][test])[:,1]
            folds.append(dict(region=region,channel=channel,feature='behaviour_only_logistic_three_fit_mice',with_behaviour=True,
                session=session,seed=0,auc=roc_auc_score(d['y'][test],score),log_loss=log_loss(d['y'][test],score),
                n_test=len(test),switches=int(d['y'][test].sum())))
        rows=[{**r,'region':region,'channel':channel} for r in baseline]
        for feature in FEATURES:
            for adjusted in [False,True]:
                key='__'.join([region,channel,feature,'with_behaviour' if adjusted else 'signal_only'])
                rows+=json.loads((OUT/'cache'/f'{key}.json').read_text())
        for row in rows:
            fit,val,test=session_split(d['g'],row['session'])
            np.testing.assert_array_equal(row['test_indices'],test)
            np.testing.assert_array_equal(row['labels'],d['y'][test])
            np.testing.assert_array_equal(row['trial_ids'],d['ids'][test])
            score=np.asarray(row['scores']);np.testing.assert_allclose(roc_auc_score(d['y'][test],score),row['auc'])
            np.testing.assert_allclose(log_loss(d['y'][test],score),row['log_loss'])
            meta={k:row[k] for k in ['region','channel','feature','with_behaviour','session','seed']}
            predictions.extend(dict(**meta,trial_id=i,label=int(y),score=float(s)) for i,y,s in zip(row['trial_ids'],row['labels'],score))
            folds.append({k:v for k,v in row.items() if k not in ['scores','labels','trial_ids','test_indices']})
    f=pd.DataFrame(folds);f.to_csv(OUT/'folds.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(cohorts).to_csv(OUT/'cohort_counts.csv',index=False)
    pd.DataFrame(strata).to_csv(OUT/'behavioural_strata.csv',index=False)
    keys=['region','channel','feature','with_behaviour']
    m=f.groupby(keys+['session'])[['auc','log_loss']].mean().reset_index()
    m.to_csv(OUT/'mouse_scores.csv',index=False)
    m.groupby(keys)[['auc','log_loss']].mean().reset_index().to_csv(OUT/'summary.csv',index=False)
    baseline=m[m.feature.eq('behaviour_only')].set_index(['region','channel','session'])
    gains=[]
    for row in m[m.with_behaviour&m.feature.isin(FEATURES)].itertuples():
        b=baseline.loc[(row.region,row.channel,row.session)]
        gains.append(dict(region=row.region,channel=row.channel,feature=row.feature,session=row.session,
            delta_auc=row.auc-b.auc,log_loss_improvement=b.log_loss-row.log_loss))
    pd.DataFrame(gains).to_csv(OUT/'incremental_gains.csv',index=False)
    atomic_json(OUT/'status.json',dict(state='complete',new_neural_fits=1525,exported_neural_folds=1650,
        behaviour_baseline_reused_on_verified_identical_cohorts=True,verified_neural_fold_scores=1650,n_transitions=436))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.workers<=4:parser.error('Use 1 to 4 workers')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):main(args.workers)
