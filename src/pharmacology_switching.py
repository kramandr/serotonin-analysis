"""Audited next-Action targets and block-preserving conventional models."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from src.features import summary_features
from src.decoding import make_models
from src.cnn_trial_signal import TrainingConfig,session_split,standardise_blocks

FEATURES=['previous_pre','previous_post','previous_full','current_pre','previous_full+current_pre']
MODELS=['mean_only','logreg_raw','hgb_summary','mlp','cnn']


def prepare(events):
    a=events[events.event_type.eq('Action')].sort_values(['recording','row_in_file']).reset_index(drop=True)
    ip,ic=[],[]
    for _,group in a.groupby('recording',sort=False):
        idx=group.index.to_numpy();ip.extend(idx[:-1]);ic.extend(idx[1:])
    ip,ic=np.array(ip),np.array(ic);previous,current=a.iloc[ip],a.iloc[ic]
    if not np.array_equal(previous.next_choice,current.choice):raise ValueError('Broken next-choice link')
    x=np.stack(a.signal);prev=x[ip];pre=x[ic,:100]
    h=np.column_stack([previous.outcome.eq('Win'),previous.choice.eq(previous.preferred_option)]).astype(float)
    y=(previous.choice.to_numpy()!=current.choice.to_numpy()).astype(int)
    ids=np.array([f'{s}:{r}->{t}' for s,r,t in zip(previous.recording,previous.row_in_file,current.row_in_file)])
    g=previous.mouse.to_numpy();assert len(set(ids))==len(ids)
    return dict(actions=a,previous=ip,current=ic,y=y,h=h,g=g,ids=ids,
        blocks={'previous_pre':(prev[:,:98],),'previous_post':(prev[:,100:198],),'previous_full':(prev,),
                'current_pre':(pre,),'previous_full+current_pre':(prev,pre)})


def classical_scores(model,blocks,history,y,fit,test):
    """Build each block's representation separately; fuse features, never time."""
    train_parts,test_parts=[],[]
    for block in blocks:
        if model=='mean_only':z=block.mean(1,keepdims=True);train_parts.append(z[fit]);test_parts.append(z[test])
        elif model=='hgb_summary':z=summary_features(block);train_parts.append(z[fit]);test_parts.append(z[test])
        elif model=='logreg_raw':
            transform=make_pipeline(StandardScaler(),PCA(n_components=20,random_state=0)).fit(block[fit])
            train_parts.append(transform.transform(block[fit]));test_parts.append(transform.transform(block[test]))
        else:raise ValueError(model)
    if history.shape[1]:train_parts.append(history[fit]);test_parts.append(history[test])
    train=np.column_stack(train_parts);held=np.column_stack(test_parts)
    estimator=(make_models()['hgb_summary'][0] if model=='hgb_summary' else
               make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=5000)))
    estimator.fit(train,y[fit]);return estimator.predict_proba(held)[:,1]


class BlockMLP(nn.Module):
    """Each raw trace has its own 84-unit encoder; late fusion with history."""
    def __init__(self,lengths,n_history=0,dropout=.3):
        super().__init__();self.n_history=n_history
        self.encoders=nn.ModuleList([nn.Sequential(nn.Flatten(),nn.Linear(length,84),nn.ReLU(),nn.Dropout(dropout)) for length in lengths])
        self.history_encoder=(nn.Sequential(nn.Linear(n_history,84),nn.ReLU(),nn.Dropout(dropout)) if not lengths else None)
        self.head=nn.Linear(84*len(lengths)+(n_history if lengths else 84),2)
    def forward(self,blocks,history):
        if len(blocks)!=len(self.encoders) or history.shape[1]!=self.n_history:raise ValueError('Invalid blocks/history')
        if not self.encoders:return self.head(self.history_encoder(history))
        learned=[encoder(block) for encoder,block in zip(self.encoders,blocks)]
        if self.n_history:learned.append(history)
        return self.head(torch.cat(learned,dim=1))


def mlp_fold(blocks,history,y,g,held_out,seed,config=TrainingConfig()):
    fit,val,test=session_split(g,held_out)
    if any(len(np.unique(y[idx]))<2 for idx in [fit,val,test]):raise ValueError('Both labels required in each split')
    torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    xs=[torch.from_numpy(b).unsqueeze(1) for b in standardise_blocks(blocks,fit)]
    h=torch.tensor(history,dtype=torch.float32);labels=torch.tensor(y,dtype=torch.long)
    model=BlockMLP([b.shape[1] for b in blocks],history.shape[1],config.dropout)
    optimizer=torch.optim.Adam(model.parameters(),lr=config.lr,weight_decay=config.weight_decay)
    criterion=nn.CrossEntropyLoss();best=float('inf');state=None;bad=0;updates=0
    for epoch in range(config.epochs):
        model.train();order=fit[torch.randperm(len(fit)).numpy()]
        for start in range(0,len(order),config.batch):
            idx=order[start:start+config.batch];optimizer.zero_grad()
            loss=criterion(model([b[idx] for b in xs],h[idx]),labels[idx]);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();updates+=1
        model.eval()
        with torch.no_grad():loss=criterion(model([b[val] for b in xs],h[val]),labels[val]).item()
        if loss<best-1e-4:
            best=loss;state={k:v.detach().clone() for k,v in model.state_dict().items()};bad=0;best_epoch=epoch+1
        else:bad+=1
        if bad>=config.patience:break
    assert updates>0 and state is not None
    model.load_state_dict(state);model.eval()
    with torch.no_grad():scores=model([b[test] for b in xs],h[test]).softmax(1)[:,1].numpy()
    return dict(scores=scores.tolist(),test_indices=test.tolist(),best_epoch=best_epoch,epochs_run=epoch+1,optimizer_updates=updates,
        fit_sessions=sorted(np.unique(g[fit]).tolist()),validation_session=str(g[val[0]]),n_parameters=sum(p.numel() for p in model.parameters()))
