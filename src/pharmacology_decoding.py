"""Audited treatment/channel views and fixed same-Action outcome inputs."""
from pathlib import Path
import csv
import hashlib
import numpy as np
import pandas as pd
from .data import LABEL_COLUMNS

CONDITIONS={'saline':'saline','cit5':'citalopram 5 mg/kg','cit10':'citalopram 10 mg/kg'}
CHANNELS=['470','410','subtracted']
WINDOWS={'pre':slice(0,98),'post':slice(100,198)}


def mouse_id(token):
    value=float(token)
    if not value.is_integer():raise ValueError(f'Invalid filename mouse token: {token}')
    return str(int(value))


def validate_views(views):
    if set(views)!=set(CHANNELS):raise ValueError('Require exactly three channel views')
    reference=views['470'][LABEL_COLUMNS+['mouse','recording','row_in_file']]
    for frame in views.values():
        pd.testing.assert_frame_equal(reference,frame[reference.columns])


def load_views(root):
    root=Path(root)
    inventory=pd.read_csv(root/'data/processed/research_foundation_v1/source_inventory.csv')
    inventory=inventory[inventory.dataset.eq('pharmacology')].copy()
    result={}
    for condition,label in CONDITIONS.items():
        treatment=inventory[inventory.condition.eq(label)]
        if treatment.empty:raise ValueError(f'Missing condition: {condition}')
        for region in ['DLS','DMS']:
            channels={c:[] for c in CHANNELS}
            for recording,files in treatment[treatment.region.eq(region)].groupby('candidate_recording',sort=True):
                if sorted(files.processing)!=sorted(CHANNELS):raise ValueError(f'Incomplete views: {condition}/{region}/{recording}')
                for item in files.itertuples():
                    path=root/item.source_file
                    if hashlib.sha256(path.read_bytes()).hexdigest()!=item.sha256:raise ValueError(f'Input changed: {path}')
                    rows=[]
                    with path.open(newline='',encoding='utf-8-sig') as handle:
                        for i,row in enumerate(csv.reader(handle)):
                            if len(row)!=8 or not row[7].strip().startswith('[') or not row[7].strip().endswith(']'):
                                raise ValueError(f'Malformed event: {path}:{i}')
                            signal=np.array([float(v) for v in row[7].strip()[1:-1].split()])
                            labels=[v.strip() for v in row[:7]]
                            if labels[2] not in ['Action','Collection'] or not np.isfinite(signal).all():raise ValueError(f'Invalid event: {path}:{i}')
                            if labels[2]=='Action' and (len(signal)!=200 or labels[4] not in ['Win','Loss']):raise ValueError(f'Invalid Action: {path}:{i}')
                            rows.append(dict(zip(LABEL_COLUMNS,labels),mouse=mouse_id(item.subject_token),recording=recording,row_in_file=i,signal=signal,source_file=item.source_file))
                    channels[item.processing].append(pd.DataFrame(rows))
            channels={c:pd.concat(parts,ignore_index=True).sort_values(['mouse','row_in_file']).reset_index(drop=True) for c,parts in channels.items()}
            validate_views(channels)
            for channel,frame in channels.items():result[condition,region,channel]=frame
    ids=[set(frame.mouse) for frame in result.values()]
    if any(s!=ids[0] for s in ids) or len(ids[0])!=5:raise ValueError('Expected same five mouse IDs across all conditions/views')
    return result,inventory


def outcome_arrays(events,window):
    a=events[events.event_type.eq('Action')].sort_values(['mouse','row_in_file']).reset_index(drop=True)
    x=np.stack(a.signal)[:,WINDOWS[window]]
    if x.shape!=(len(a),98) or not np.isfinite(x).all():raise ValueError('Invalid outcome trace block')
    y=a.outcome.eq('Win').to_numpy(int);g=a.mouse.to_numpy()
    ids=np.array([f'{rec}:{row}' for rec,row in zip(a.recording,a.row_in_file)])
    if len(set(ids))!=len(ids):raise ValueError('Duplicate Action IDs')
    if any(len(np.unique(y[g==m]))!=2 for m in np.unique(g)):raise ValueError('Each held-out mouse requires both Win and Loss')
    return a,x,y,g,ids
