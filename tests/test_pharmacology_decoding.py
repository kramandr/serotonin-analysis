import numpy as np
import pandas as pd
import pytest
from src.pharmacology_decoding import mouse_id,outcome_arrays,validate_views
from src.data import LABEL_COLUMNS
from src.cnn_trial_signal import session_split


def events():
    rows=[]
    for mouse in ['49','58','59','60','61']:
        for i,outcome in enumerate(['Win','Loss']):
            row=dict(zip(LABEL_COLUMNS,['pref','pref','Action','choice',outcome,'Collected','next']))
            row.update(mouse=mouse,recording=f'dose/{mouse}',row_in_file=i,signal=np.arange(200,dtype=float)+1000*i)
            rows.append(row)
    return pd.DataFrame(rows)


def test_explicit_mouse_identity_is_stable_across_dose_session_tokens():
    assert mouse_id('49.0')==mouse_id(49)=='49'
    with pytest.raises(ValueError):mouse_id('49.5')


def test_outcome_prepost_are_same_actions_labels_and_98_real_samples():
    e=events();a,pre,y,g,ids=outcome_arrays(e,'pre');_,post,y2,g2,ids2=outcome_arrays(e,'post')
    np.testing.assert_array_equal(pre[0],np.arange(98));np.testing.assert_array_equal(post[0],np.arange(100,198))
    np.testing.assert_array_equal(y,y2);np.testing.assert_array_equal(g,g2);np.testing.assert_array_equal(ids,ids2)
    assert len(y)==10 and set(y)=={0,1}
    for held in np.unique(g):
        fit,val,test=session_split(g,held)
        assert set(g[test])=={held} and held not in set(g[fit])|set(g[val])
        assert len(set(g[fit]))==3 and len(set(g[val]))==1


def test_channels_must_share_actual_event_labels_and_rows():
    views={c:events() for c in ['470','410','subtracted']};validate_views(views)
    views['410'].loc[0,'outcome']='Loss'
    with pytest.raises(AssertionError):validate_views(views)


def test_degenerate_held_out_outcomes_rejected_before_training():
    e=events();e.loc[e.mouse.eq('49'),'outcome']='Win'
    with pytest.raises(ValueError,match='both Win and Loss'):outcome_arrays(e,'post')
