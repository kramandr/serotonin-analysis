"""Matched saline pre-action CNN control; verify and reuse completed post fits."""
from pathlib import Path
import base64
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from scripts.run_presentation_experiments import saline_views,arrays
from scripts.run_cnn_inference import atomic_json
from src.data import TIME
from src.deep_baselines import CNNClassifier,train_eval_fold

OUT=ROOT/'results/metrics/saline_cnn_prepost_v1'
FIG=ROOT/'results/figures/saline_cnn_prepost_v1'
BASE=ROOT/'results/metrics/presentation_experiments_v1'


def verify(result,y,g,ids):
    """Recompute every fold score and ensure exactly the intended held-out rows."""
    for fold in result['folds']:
        session,seed=fold['session'],fold['seed']
        rows=[r for r in result['predictions'] if r['session']==session and r['seed']==seed]
        mask=g==session
        assert [r['trial_id'] for r in rows]==ids[mask].tolist()
        np.testing.assert_array_equal([r['label'] for r in rows],y[mask])
        scores=np.array([r['score'] for r in rows])
        np.testing.assert_allclose(roc_auc_score(y[mask],scores),fold['auc'],atol=1e-12)
        np.testing.assert_allclose(log_loss(y[mask],scores,labels=[0,1]),fold['log_loss'],atol=1e-12)
    expected={(str(s),i) for s in np.unique(g) for i in range(5)}
    assert {(r['session'],r['seed']) for r in result['folds']}==expected
    assert len(result['folds'])==25 and len(result['predictions'])==len(y)*5


def main():
    old=json.loads((BASE/'manifest.json').read_text())
    for source,digest in old['source_sha256'].items():
        assert hashlib.sha256((ROOT/source).read_bytes()).hexdigest()==digest,source
    assert old['versions']==dict(numpy=np.__version__,sklearn=sklearn.__version__,torch=torch.__version__)
    views,inventory=saline_views()
    OUT.mkdir(exist_ok=True);(OUT/'cache').mkdir(exist_ok=True)
    sources=[Path(__file__),ROOT/'scripts/run_presentation_experiments.py',ROOT/'src/deep_baselines.py',
             ROOT/'src/data.py',ROOT/'src/operator_model.py',BASE/'manifest.json']
    sources += [ROOT/p for p in inventory.source_file]
    post_paths=[BASE/'cache'/f'{region}__{channel}__outcome__samples100_198__cnn_session.json'
                for region in views for channel in views[region]]
    sources+=post_paths
    manifest=dict(protocol='saline-cnn-prepost-v1',target='Win=1, Loss=0 on the same Action',
        pre_indices=[0,98],post_indices=[100,198],pre_actual_seconds=TIME[:98][[0,-1]].tolist(),
        post_actual_seconds=TIME[100:198][[0,-1]].tolist(),seeds=list(range(5)),epochs=60,
        validation='Outer held-out mouse, cyclic next sorted mouse for validation; three fitting mice. Same folds/seeds/trials for pre/post. Historical 98-sample windows retained.',
        grouping='User-confirmed filename mouse identity and original time grid, 2026-11-06.',
        inference='Observed control only; no new p-values or calibrated population intervals. No attribution to serotonin or advance reward prediction.',
        versions=old['versions'],sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    path=OUT/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==manifest,'Manifest mismatch'
    atomic_json(path,manifest)
    # Exclusive lock protects per-fit checkpoints from concurrent writers.
    lock=OUT/'run.lock'
    with lock.open('x') as handle:handle.write('saline-cnn-prepost-v1')
    try:
        folds,predictions,counts=[],[],[]
        for region,channels in views.items():
            reference=None
            for channel,events in channels.items():
                a,x=arrays(events);y=a.outcome.eq('Win').to_numpy(int);g=a.session.to_numpy()
                ids=np.array([f'{s}:{r}' for s,r in zip(a.session,a.row_in_file)])
                labels=a[['session','row_in_file','outcome']]
                if reference is None:reference=labels
                else:pd.testing.assert_frame_equal(reference,labels)
                post=json.loads((BASE/'cache'/f'{region}__{channel}__outcome__samples100_198__cnn_session.json').read_text())
                verify(post,y,g,ids)
                checkpoint=OUT/'cache'/f'{region}__{channel}__pre.json'
                pre=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(folds=[],predictions=[])
                done={(r['session'],r['seed']) for r in pre['folds']}
                for seed in range(5):
                    for session in sorted(np.unique(g)):
                        if (session,seed) in done:continue
                        auc,scores=train_eval_fold(lambda:CNNClassifier(),x[:,:98],y,g,session,
                                                   epochs=60,seed=seed,validation='session')
                        test=g==session
                        pre['folds'].append(dict(session=str(session),seed=seed,auc=float(auc),
                            log_loss=log_loss(y[test],scores,labels=[0,1]),n_test=int(test.sum()),positives=int(y[test].sum())))
                        pre['predictions'].extend(dict(session=str(session),seed=seed,trial_id=str(i),label=int(v),score=float(s))
                            for i,v,s in zip(ids[test],y[test],scores))
                        atomic_json(checkpoint,pre)
                        print(f'{region} {channel} pre: seed {seed}, test {session} complete',flush=True)
                verify(pre,y,g,ids)
                for window,result in [('pre',pre),('post',post)]:
                    meta=dict(region=region,channel=channel,window=window,model='cnn_session',target='Win_vs_Loss')
                    folds.extend({**r,**meta} for r in result['folds'])
                    predictions.extend({**r,**meta} for r in result['predictions'])
                counts.extend(dict(region=region,channel=channel,mouse=s,n_trials=int((g==s).sum()),wins=int(y[g==s].sum()),losses=int((1-y[g==s]).sum())) for s in np.unique(g))
                print(f'{region} {channel} verified: pre {np.mean([r["auc"] for r in pre["folds"]]):.4f}, post {np.mean([r["auc"] for r in post["folds"]]):.4f}',flush=True)
        f=pd.DataFrame(folds);p=pd.DataFrame(predictions)
        f.to_csv(OUT/'folds.csv',index=False);p.to_csv(OUT/'predictions.csv',index=False)
        pd.DataFrame(counts).to_csv(OUT/'cohort_counts.csv',index=False)
        r=f.groupby(['region','channel','window','session']).auc.mean().reset_index()
        r.to_csv(OUT/'mouse_scores.csv',index=False)
        r.groupby(['region','channel','window']).auc.agg(['mean','min','max','count']).reset_index().to_csv(OUT/'summary.csv',index=False)
        paired=r.pivot(index=['region','channel','session'],columns='window',values='auc').reset_index()
        paired['post_minus_pre']=paired.post-paired.pre
        paired.to_csv(OUT/'paired_mouse_differences.csv',index=False)
        atomic_json(OUT/'status.json',dict(state='complete',new_pre_fits=150,reused_post_fits=150,
            verified_fold_scores=len(f),matched_channels=True))
        report(r,paired,manifest)
    finally:lock.unlink(missing_ok=True)


def report(r,paired,manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import nbformat as nbf
    FIG.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharey=True)
    for i,region in enumerate(['DLS','DMS']):
        for j,channel in enumerate(['470','410','subtracted']):
            ax=axes[i,j];q=paired[paired.region.eq(region)&paired.channel.eq(channel)]
            for row in q.itertuples():ax.plot([0,1],[row.pre,row.post],color='.65',alpha=.7,lw=1,marker='o',ms=4)
            means=q[['pre','post']].mean()
            ax.plot([0,1],means,color='#0072B2',lw=2,marker='D',ms=6)
            ax.axhline(.5,color='.4',lw=.8,ls='--')
            ax.set(xticks=[0,1],xticklabels=['Pre-action','Post-action'],ylim=(0,1),
                   title=f'{region} / {channel}\n{means.pre:.3f} → {means.post:.3f}')
            if j==0:ax.set_ylabel('Held-out mouse AUROC')
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Saline CNN: same-trial Win versus Loss\nFive matched mice; mouse scores average seeds 0–4; grey lines=mice, blue=equal-mouse mean',fontsize=12)
    fig.tight_layout()
    for ext in ['png','svg','pdf']:fig.savefig(FIG/f'saline_cnn_prepost.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    summary=r.groupby(['region','channel','window']).auc.mean().unstack('window').reset_index()
    summary['post_minus_pre']=summary.post-summary.pre
    lines=['| Region | Channel | Pre AUROC | Post AUROC | Post − pre |','|---|---|---:|---:|---:|']
    lines += [f'| {v.region} | {v.channel} | {v.pre:.3f} | {v.post:.3f} | {v.post_minus_pre:+.3f} |' for v in summary.itertuples()]
    text='''# Saline CNN pre/post control — 6 November 2026

Target: Win=1 versus Loss=0 on the same Action trial. Separate CNN fits for DLS/DMS × 470/410/subtracted, without behavioural inputs. Previous/current trace pairs are not used in this outcome benchmark.

Input: unaltered supplied Action trace, 98 samples. Pre indices 0:98 (actual -5.000 to -0.140 s); post indices 100:198 (actual +0.010 to +4.870 s). Historical windows retained for matched comparisons to the previous run. They exclude the final two pre-zero samples and final two available post samples. Grid follows the user's raw-header clarification. No new subtraction, baseline correction or interpolation.

Model: existing CNNClassifier, unchanged encoder and classification head. Frozen training protocol: seeds 0–4, maximum 60 epochs, training-only normalization, early stopping on a whole validation mouse. Outer test mouse untouched; of the other four mice the next sorted mouse cyclically validates and three fit. Five outer test mice. All 150 post fits reused only after verifying source/data/environment hashes, trial identities, labels and scores. 150 new pre fits. Every one of the 300 fold AUROCs and log losses is independently recomputed from held-out predictions.

Grey lines are five mouse scores (seeds averaged within mouse); blue means weight mice equally. Across-mouse ranges are descriptive, not calibrated population confidence intervals. No new null draws, formal pre/post difference test or channel correction family was run. Above-.5 observed pre AUROC alone is not established prospective prediction. Next steps for any apparently elevated pre result: its own selection-aware null, and incremental comparison against the chosen-option reward-probability baseline. Pre fluorescence can also reflect earlier behaviour/outcomes; outcome decoding does not establish serotonin specificity.

'''+ '\n'.join(lines)+'''

Inspect summary.csv for means/ranges, mouse_scores.csv for seed-averaged held-out mouse scores, folds.csv for each mouse/seed, predictions.csv for each held-out trial/seed, cohort_counts.csv for class counts, paired_mouse_differences.csv for direct paired differences and manifest.json for source hashes, versions and exact windows. Check status.json for completion. Earlier outputs were preserved.
'''
    (OUT/'README.md').write_text(text,encoding='utf-8')
    (ROOT/'docs/SALINE_CNN_PREPOST_20261106.md').write_text(text,encoding='utf-8')
    nb=nbf.v4.new_notebook()
    code="""from pathlib import Path
import pandas as pd
from IPython.display import display, Image
ROOT = Path.cwd()
if not (ROOT / 'results').exists(): ROOT = ROOT.parent
OUT = ROOT / 'results/metrics/saline_cnn_prepost_v1'
summary = pd.read_csv(OUT / 'summary.csv')
display(summary)
display(Image(filename=str(ROOT / 'results/figures/saline_cnn_prepost_v1/saline_cnn_prepost.png')))
"""
    cell=nbf.v4.new_code_cell(code,execution_count=1)
    cell.outputs=[nbf.v4.new_output('display_data',data={'text/html':pd.read_csv(OUT/'summary.csv').to_html(index=False),'text/plain':summary.to_string(index=False)}),
                  nbf.v4.new_output('display_data',data={'image/png':base64.b64encode((FIG/'saline_cnn_prepost.png').read_bytes()).decode()})]
    nb.cells=[nbf.v4.new_markdown_cell(text),cell,nbf.v4.new_code_cell("mouse_scores = pd.read_csv(OUT / 'mouse_scores.csv')\ndisplay(mouse_scores)\n# Per-trial evidence:\npredictions = pd.read_csv(OUT / 'predictions.csv')\ndisplay(predictions.head())")]
    nb.metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'))
    nbf.write(nb,ROOT/'notebooks/13_saline_cnn_prepost.ipynb')
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):main()
