"""Matched session-validation pre/post scores; reuse verified post fits."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from src.data import load_all,get_xy,PRE_WINDOW
from src.deep_baselines import train_eval_fold,CNNClassifier,MLPClassifier


def main():
    torch.set_num_threads(1)
    base=ROOT/'results/metrics/winloss_baseline';out=ROOT/'results/metrics/matched_neural_prepost_v1';out.mkdir(exist_ok=True)
    manifest=json.loads((base/'manifest.json').read_text())
    for p,d in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==d,p
    import sklearn
    assert manifest['versions']['numpy']==np.__version__ and manifest['versions']['sklearn']==sklearn.__version__ and manifest['versions']['torch']==torch.__version__
    X,y,g=get_xy(load_all(ROOT/'data/raw'),'is_win',PRE_WINDOW);assert X.shape==(408,98)
    config=dict(post_manifest=manifest,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),pre_window='-5 to -0.1 s, 98 samples',inference='Observed pre/post comparison only. Existing post p-values do not test pre or post-minus-pre.')
    m=out/'manifest.json'
    if m.exists():assert json.loads(m.read_text())==config
    m.write_text(json.dumps(config,indent=2))
    path=out/'pre_cache.json';rows=json.loads(path.read_text()) if path.exists() else []
    done={(r['model'],r['seed'],r['session']) for r in rows}
    for model in ['cnn','mlp']:
        for seed in range(5):
            for session in sorted(np.unique(g)):
                if (model,seed,str(session)) in done:continue
                build=(lambda:CNNClassifier()) if model=='cnn' else (lambda:MLPClassifier(98))
                auc,scores=train_eval_fold(build,X,y,g,session,epochs=60,seed=seed,validation='session')
                rows.append(dict(model=model,seed=seed,session=str(session),auc=auc,scores=scores.tolist(),test_indices=np.flatnonzero(g==session).tolist(),window='pre'))
                temp=path.with_suffix('.tmp');temp.write_text(json.dumps(rows));temp.replace(path)
                print(model,seed,session,'complete',flush=True)
    post=json.loads((base/'cache/observed.json').read_text())
    post=[dict(r,model=r['model'].split('_')[0],window='post') for r in post if r['model'] in ['cnn_session','mlp_session']]
    f=pd.DataFrame(rows+post);assert len(f)==100
    f.to_csv(out/'folds.csv',index=False)
    f.groupby(['model','window']).auc.mean().to_csv(out/'summary.csv')
    (out/'status.json').write_text(json.dumps(dict(state='complete',pre_fits=50,post_reused=50)))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
