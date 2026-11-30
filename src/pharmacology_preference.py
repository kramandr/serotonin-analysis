"""Same-Action trained-preference labels and matched signal windows."""
import numpy as np

FEATURES = ['current_pre', 'current_post', 'current_full']
WINDOWS = {'current_pre': slice(0, 98), 'current_post': slice(100, 198),
           'current_full': slice(0, 200)}
# Retain the supplied RightW_RightW spelling, as in the switching fleet.
# Labels are matched exactly; no physical-option recoding is inferred here.
OPTIONS = {'LeftW_LeftR', 'LeftW_RightR', 'RightW_LeftR', 'RightW_RightR', 'RightW_RightW'}


def prepare(events):
    actions = events[events.event_type.eq('Action')].sort_values(
        ['recording', 'row_in_file']).reset_index(drop=True)
    if actions.empty:
        raise ValueError('No Action trials')
    for field in ['choice', 'preferred_option']:
        if not actions[field].isin(OPTIONS).all():
            raise ValueError(f'Unknown or missing {field}')
    if actions.groupby('recording').preferred_option.nunique().ne(1).any():
        raise ValueError('Pre-session preference changes within a recording')
    x = np.stack(actions.signal)
    if x.shape != (len(actions), 200) or not np.isfinite(x).all():
        raise ValueError('Require exactly 200 finite same-Action samples')
    y = actions.choice.eq(actions.preferred_option).to_numpy(int)
    groups = actions.mouse.to_numpy()
    ids = np.array([f'{r}:{i}' for r, i in zip(actions.recording, actions.row_in_file)])
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate Action IDs')
    if any(len(np.unique(y[groups == mouse])) != 2 for mouse in np.unique(groups)):
        raise ValueError('Each held-out mouse requires both preference classes')
    return dict(actions=actions, y=y, g=groups, ids=ids,
                blocks={name: (x[:, window],) for name, window in WINDOWS.items()})
