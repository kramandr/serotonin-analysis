"""Same-choice preference decoding from audited Collection-aligned traces."""
import numpy as np
import pandas as pd

from .cnn_trial_signal import session_split
from .pharmacology_preference import OPTIONS, FEATURES, WINDOWS

COHORTS = ['rewarded', 'all_collections']


def paired_collections(events):
    """Link each Collection to its preceding Action without requiring a next trial."""
    if events.duplicated(['recording', 'row_in_file']).any():
        raise ValueError('Duplicate event IDs')
    rows, audit = [], []
    for recording, group in events.groupby('recording', sort=True):
        actions = group[group.event_type.eq('Action')]
        for field in ['choice', 'preferred_option']:
            if not actions[field].isin(OPTIONS).all():
                raise ValueError(f'Unknown or missing {field}')
        if actions.preferred_option.nunique() != 1:
            raise ValueError('Pre-session preference changes within a recording')
        previous, used = None, set()
        for row in group.sort_values('row_in_file').itertuples(index=False):
            if row.event_type == 'Action':
                previous = row
                continue
            if row.event_type != 'Collection' or previous is None:
                raise ValueError('Collection without preceding Action or unknown event')
            if previous.row_in_file in used:
                raise ValueError('Duplicate Collection for one Action')
            for field in ['choice', 'preferred_option', 'best_option', 'outcome', 'collected', 'mouse']:
                if getattr(row, field) != getattr(previous, field):
                    raise ValueError(f'Action/Collection {field} mismatch')
            if previous.collected != 'Collected' or previous.outcome not in ['Win', 'Loss']:
                raise ValueError('Invalid collected Action')
            signal = np.asarray(row.signal)
            if signal.shape != (500,) or not np.isfinite(signal).all():
                raise ValueError('Require 500 finite Collection samples')
            used.add(previous.row_in_file)
            rows.append(dict(recording=recording, mouse=previous.mouse,
                action_row=previous.row_in_file, collection_row=row.row_in_file,
                choice=previous.choice, preferred_option=previous.preferred_option,
                outcome=previous.outcome, signal=signal,
                trial_id=f'{recording}:{previous.row_in_file}'))
        for action in actions.itertuples(index=False):
            audit.append(dict(recording=recording, mouse=action.mouse,
                action_row=action.row_in_file, outcome=action.outcome,
                collected=action.collected, has_collection=action.row_in_file in used))
    if not rows:
        raise ValueError('No Collection trials')
    return pd.DataFrame(rows), pd.DataFrame(audit)


def prepare(events):
    collections, audit = paired_collections(events)
    result = {}
    for cohort in COHORTS:
        frame = collections[collections.outcome.eq('Win')].copy() if cohort == 'rewarded' else collections.copy()
        frame = frame.reset_index(drop=True)
        y = frame.choice.eq(frame.preferred_option).to_numpy(int)
        g = frame.mouse.to_numpy()
        if set(g) != set(events.mouse):
            raise ValueError('Collection cohort loses a mouse')
        for mouse in sorted(np.unique(g)):
            fit, val, test = session_split(g, mouse)
            if any(len(np.unique(y[idx])) != 2 for idx in [fit, val, test]):
                raise ValueError('Both preference classes required in every split')
            if len(fit) < 20:
                raise ValueError('Insufficient fitting trials for frozen PCA20')
        x = np.stack(frame.signal)
        result[cohort] = dict(y=y, g=g, ids=frame.trial_id.to_numpy(), trials=frame,
            pairing_audit=audit,
            blocks={name: (x[:, window],) for name, window in WINDOWS.items()})
    return result
