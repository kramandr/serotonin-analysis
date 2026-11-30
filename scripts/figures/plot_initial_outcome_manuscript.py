"""Plot saved outcome scores; no model fitting or population CI estimation."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/figures/initial_outcome_manuscript'
MODELS = ['mean_only', 'logreg_raw', 'hgb_summary', 'mlp_session', 'cnn_session']
LABELS = ['Mean logistic', 'PCA logistic', 'Summary boosting', 'MLP', 'Temporal CNN']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'results/metrics/winloss_baseline/folds.csv'
    summary_source = ROOT / 'results/metrics/winloss_baseline/summary.csv'
    folds = pd.read_csv(source, usecols=['model', 'seed', 'session', 'auc'])
    scores = (folds[folds.model.isin(MODELS)]
              .groupby(['model', 'session'], as_index=False).auc.mean())
    assert scores.groupby('model').size().eq(5).all()
    stats = scores.groupby('model').auc.agg(['mean', 'std']).reindex(MODELS)
    saved = pd.read_csv(summary_source).set_index('model')
    np.testing.assert_allclose(stats['mean'], saved.loc[MODELS, 'mean_auroc'], atol=1e-12)
    scores.to_csv(OUT / 'mouse_scores.csv', index=False)
    stats.rename(columns={'std': 'sd_across_mice'}).to_csv(OUT / 'summary.csv')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 4.0), sharey=True,
                             gridspec_kw={'width_ratios': [3, 2]})
    mice = sorted(scores.session.unique())
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#8A6500']
    offsets = np.linspace(-.17, .17, 5)
    for ax, keys, title in [(axes[0], MODELS[:3], 'Classical models (4 fitting mice)'),
                            (axes[1], MODELS[3:], 'Neural models (3 fitting mice)')]:
        ax.axhline(.5, color='#555555', linestyle='--', linewidth=1, zorder=0)
        ax.grid(axis='y', color='#E6E6E6', linewidth=.6, zorder=0)
        for x, key in enumerate(keys):
            row = stats.loc[key]
            ax.errorbar(x, row['mean'], yerr=row['std'], fmt='D', color='#202020',
                        markersize=6, capsize=5, linewidth=1.5, zorder=4)
            for offset, mouse, color in zip(offsets, mice, colors):
                value = scores.loc[(scores.model == key) & (scores.session == mouse), 'auc'].item()
                ax.scatter(x + offset, value, color=color, s=32, edgecolors='white',
                           linewidth=.5, zorder=3)
            ax.text(x, .965, f"{row['mean']:.3f}", ha='center', va='top', fontsize=10,
                    fontweight='bold' if key == 'hgb_summary' else 'normal')
        ax.set_xticks(range(len(keys)), [LABELS[MODELS.index(k)] for k in keys])
        ax.set_xlim(-.5, len(keys)-.5)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.01, .1))
        ax.set_title(title, fontsize=10, pad=11)
    axes[0].set_ylabel('Held-out-mouse AUROC ↑ (higher is better)')
    handles = [Line2D([], [], color=c, marker='o', linestyle='none', markersize=5,
                      label=f'Mouse {m}') for c, m in zip(colors, mice)]
    handles += [Line2D([], [], color='#202020', marker='D', linestyle='-',
                       label='Mean ± SD across mice'),
                Line2D([], [], color='#555555', linestyle='--', label='Chance (0.5)')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.085, right=.985, top=.88, bottom=.27, wspace=.15)
    for ext in ['pdf', 'svg', 'png']:
        fig.savefig(OUT / f'initial_outcome_decoding.{ext}', dpi=600, facecolor='white')
    fig.savefig(OUT / 'preview.png', dpi=160, facecolor='white')
    plt.close(fig)
    caption = r'''\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{initial_outcome_decoding.pdf}
\caption{Outcome decoding from post-wheel-turn fluorescence in the initial
DLS dataset (408 trials, five mice). Colored dots show each held-out mouse's
AUROC; black diamonds and error bars show the equal-mouse mean and standard
deviation across the five mice. Error bars describe between-mouse variability,
not confidence intervals. For neural models, AUROC was averaged across five
training runs per test mouse before summarizing across mice. Classical models
fitted four mice; neural models fitted three, with a fourth used for validation
and the fifth for testing. All preprocessing was fitted on fitting data only.
The dashed line marks chance-level discrimination (AUROC 0.5); higher is better.
Numbers show mean AUROC; bold identifies the highest observed mean and does
not establish model superiority. Overlapping training sets limit interpretation
of mouse scores as independent estimates of generalization performance.}
\label{fig:initial_outcomes}
\end{figure}
'''
    (OUT / 'figure.tex').write_text(caption, encoding='utf-8')
    (OUT / 'provenance.json').write_text(json.dumps({
        'sources': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [source, summary_source]},
        'error_bars': 'sample standard deviation across five seed-averaged mouse scores; ddof=1',
        'confidence_intervals': False,
        'models_refitted': False,
    }, indent=2), encoding='utf-8')
    print(stats.round(4).to_string())
    print(OUT)


if __name__ == '__main__':
    main()
