"""Export manuscript Q1 tables from saved scores, without fitting models."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['mean_only', 'logreg_raw', 'hgb_summary', 'mlp', 'cnn']


def read(run, name='summary.csv'):
    return pd.read_csv(ROOT / 'results/metrics' / run / name,
                       dtype={'channel': str, 'mouse': str, 'session': str})


def manuscript_tables():
    folds = read('winloss_baseline', 'folds.csv')
    initial_models = MODELS[:3] + ['mlp_session', 'cnn_session']
    mice = (folds[folds.model.isin(initial_models)]
            .groupby(['model', 'session']).auc.mean())
    initial = mice.groupby('model').agg(['mean', 'std']).reindex(initial_models)

    outcome = read('pharmacology_winloss_v1')
    post = outcome[outcome.model.eq('cnn_session') & outcome.window.eq('post')]
    index = pd.MultiIndex.from_product(
        [['DLS', 'DMS'], ['470', '410', 'subtracted']], names=['region', 'channel'])
    table2 = post.pivot(index=['region', 'channel'], columns='condition', values='mean')
    table2 = table2.reindex(index)[['saline', 'cit5', 'cit10']]

    collection = read('collection_preference_windows_v1')
    q = collection[(collection.condition == 'saline') & (collection.region == 'DLS') &
                   (collection.channel == '470') & (collection.cohort == 'rewarded')]
    table3 = q.pivot(index='model', columns='feature', values='auc').reindex(MODELS)
    table3 = table3[['manuscript_m1_4', 'bin_0_5', 'full_25s']]

    full = read('pharmacology_winloss_full_v1', 'all_windows_mouse_scores.csv')
    q = full[(full.model == 'cnn_session') & (full.condition == 'saline') &
             (full.region == 'DLS') & (full.channel == 'subtracted')]
    figure2 = q.groupby('window').auc.agg(['mean', 'std']).reindex(['pre', 'post', 'full'])

    preference = read('pharmacology_preference_v1')
    table6 = preference.groupby('model').auc.agg(['min', 'max']).reindex(MODELS)
    switching = read('pharmacology_switching_v1')
    q = switching[(switching.model == 'cnn') & (switching.feature == 'previous_full') &
                  ~switching.with_behaviour]
    switching_range = pd.DataFrame({'min': [q.auc.min()], 'max': [q.auc.max()]},
                                   index=pd.Index(['cnn'], name='model'))
    return dict(figure1=initial, table2=table2, table3=table3,
                figure2=figure2, table6=table6, switching_range=switching_range)


def main():
    output = ROOT / 'results/manuscript'
    output.mkdir(parents=True, exist_ok=True)
    for name, table in manuscript_tables().items():
        table.to_csv(output / f'{name}.csv')
        print(f'{name}\n{table.round(3).to_string()}\n')


if __name__ == '__main__':
    main()
