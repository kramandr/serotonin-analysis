import numpy as np
import pandas as pd
import torch
from src.pharmacology_switching import prepare,BlockMLP,mlp_fold,classical_scores
from src.cnn_trial_signal import TrainingConfig


def test_preference_uses_presession_preferred_field_not_best_and_pairs_stay_in_recording():
    rows=[]
    for recording,mouse in [('dose/49','49'),('dose/58','58')]:
        for i,c in enumerate(['LeftW_LeftR','LeftW_RightR','LeftW_RightR']):
            rows.append(dict(recording=recording,mouse=mouse,row_in_file=i*2,event_type='Action',choice=c,
                next_choice=['LeftW_RightR','LeftW_RightR','terminal'][i],outcome=['Win','Loss','Win'][i],
                preferred_option='LeftW_LeftR',best_option='LeftW_RightR',signal=np.arange(200,dtype=float)+i*1000))
    d=prepare(pd.DataFrame(rows))
    np.testing.assert_array_equal(d['y'],[1,0,1,0]);np.testing.assert_array_equal(d['h'],[[1,1],[0,0],[1,1],[0,0]])
    both=d['blocks']['previous_full+current_pre'];assert len(both)==2
    assert both[0].shape==(4,200) and both[1].shape==(4,100)


def test_mlp_encodes_raw_blocks_separately_and_retains_small_training_batches():
    model=BlockMLP([200,100],2).eval();lengths=[];handles=[]
    for enc in model.encoders:handles.append(enc.register_forward_pre_hook(lambda m,args:lengths.append(args[0].shape[-1])))
    with torch.no_grad():assert model([torch.randn(4,1,200),torch.randn(4,1,100)],torch.zeros(4,2)).shape==(4,2)
    for h in handles:h.remove()
    assert lengths==[200,100]
    groups=np.repeat(['a','b','c','d','e'],4);y=np.tile([0,1],10)
    result=mlp_fold((np.random.default_rng(4).normal(size=(20,98)),),np.zeros((20,0)),y,groups,'a',3,TrainingConfig(epochs=1))
    assert result['optimizer_updates']==1


def test_classical_pca_does_not_fit_using_other_held_out_trials():
    rng=np.random.default_rng(1);x=rng.normal(size=(60,100));y=np.tile([0,1],30)
    fit=np.arange(48);test=np.arange(48,60);h=np.empty((60,0))
    before=classical_scores('logreg_raw',(x,),h,y,fit,test)
    x[-1]+=1e9
    after=classical_scores('logreg_raw',(x,),h,y,fit,test)
    np.testing.assert_allclose(before[0],after[0],atol=1e-12)


def test_mlp_held_out_labels_cannot_change_fitted_predictions():
    torch.set_num_threads(1);rng=np.random.default_rng(5)
    blocks=(rng.normal(size=(40,200)),rng.normal(size=(40,100)))
    h=rng.integers(0,2,size=(40,2));groups=np.repeat(['a','b','c','d','e'],8);y=np.tile([0,1],20)
    config=TrainingConfig(epochs=2)
    original=mlp_fold(blocks,h,y,groups,'a',4,config)
    changed=y.copy();changed[groups=='a']=1-changed[groups=='a']
    repeat=mlp_fold(blocks,h,changed,groups,'a',4,config)
    np.testing.assert_array_equal(original['scores'],repeat['scores'])
