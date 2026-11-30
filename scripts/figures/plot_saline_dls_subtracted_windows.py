"""Single-panel appendix figure from saved CNN outcome scores; no fitting."""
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
OUT = ROOT / 'results/figures/saline_dls_subtracted_windows'


def main():
    source = ROOT / 'results/metrics/pharmacology_winloss_full_v1/all_windows_mouse_scores.csv'
    data = pd.read_csv(source, dtype={'mouse': str})
    q = data[(data.model == 'cnn_session') & (data.condition == 'saline') &
             (data.region == 'DLS') & (data.channel == 'subtracted')]
    scores = q.pivot(index='mouse', columns='window', values='auc')[['pre', 'post', 'full']]
    assert scores.shape == (5, 3) and scores.notna().all().all()
    means, sd = scores.mean(), scores.std(ddof=1)
    OUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT / 'mouse_scores.csv')
    pd.DataFrame({'mean_auroc': means, 'sd_across_mice': sd}).to_csv(OUT / 'summary.csv')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#8A6500']
    for (_, row), color in zip(scores.iterrows(), colors):
        ax.plot(range(3), row, color=color, alpha=.6, linewidth=1,
                marker='o', markersize=4, zorder=2)
    ax.errorbar(np.arange(3) + .07, means, yerr=sd, color='#202020',
                fmt='D', markersize=6, capsize=4, linewidth=1.4, zorder=4)
    for x, value in enumerate(means):
        ax.text(x + .07, 1.015, f'{value:.3f}', ha='center', va='bottom', fontsize=10)
    ax.axhline(.5, color='#555555', linestyle='--', linewidth=1, zorder=0)
    ax.set_xticks(range(3), ['Pre-event', 'Post-event', 'Full trace'])
    ax.set_xlim(-.35, 2.35)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.set_ylabel('Outcome-decoding AUROC ↑')
    ax.grid(axis='y', color='#E8E8E8', linewidth=.6, zorder=0)
    fig.legend(handles=[Line2D([], [], color='#777777', marker='o', linewidth=1,
                               label='Individual mouse'),
                        Line2D([], [], color='#202020', marker='D', linestyle='none',
                               label='Mean ± SD')],
               loc='lower center', ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.16, right=.97, bottom=.23, top=.88)
    for ext in ['pdf', 'svg', 'png']:
        fig.savefig(OUT / f'saline_dls_subtracted_windows.{ext}', dpi=600, facecolor='white')
    fig.savefig(OUT / 'preview.png', dpi=160, facecolor='white')
    plt.close(fig)
    (OUT / 'figure.tex').write_text(r'''\begin{figure}[htbp]
\centering
\includegraphics[width=0.65\linewidth]{saline_dls_subtracted_windows.pdf}
\caption{CNN outcome decoding from saline DLS subtracted fluorescence using
pre-wheel-turn, post-wheel-turn, and full traces. Colored points and lines
show five held-out mice; black diamonds and error bars show mean $\pm$ SD.
Neural scores are averaged across five training runs per mouse.
The dashed line marks AUROC 0.5; higher is better.}
\label{fig:saline_dls_windows}
\end{figure}
''', encoding='utf-8')
    (OUT / 'provenance.json').write_text(json.dumps(dict(
        source=str(source.relative_to(ROOT)), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        model='cnn_session', condition='saline', region='DLS', channel='subtracted',
        models_refitted=False, error_bars='Sample SD across five seed-averaged mouse scores; not confidence intervals'),
        indent=2), encoding='utf-8')
    print(pd.DataFrame({'mean': means, 'sd': sd}).round(4).to_string())


if __name__ == '__main__':
    main()
