"""Render the matched Win/Loss baseline without treating partial nulls as inference."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    out = ROOT / 'results/metrics/winloss_baseline'
    status = json.loads((out/'status.json').read_text())
    if not status['observed_complete']:
        raise ValueError('Observed fits are incomplete')
    summary = pd.read_csv(out/'summary.csv').set_index('model')
    folds = pd.read_csv(out/'folds.csv')
    names = dict(mean_only='Mean-only logistic', logreg_raw='Logistic + PCA(20)',
                 hgb_summary='Summary gradient boosting', mlp_trial='MLP: trial-level validation',
                 mlp_session='MLP: whole-session validation', cnn_trial='CNN: trial-level validation',
                 cnn_session='CNN: whole-session validation')
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (key, row) in enumerate(summary.iterrows()):
        values = folds[folds.model == key].groupby('session').auc.mean().to_numpy()
        ax.scatter(values, np.full(len(values), i), color='#888888', alpha=.65, s=22)
        ax.scatter(row.mean_auroc, i, color='#0072B2', s=70, zorder=3)
        ax.text(.99, i, f'{row.mean_auroc:.3f}', ha='right', va='center')
    ax.set(yticks=range(len(summary)), yticklabels=[names[k] for k in summary.index],
           xlim=(0, 1), xlabel='Held-out-session AUROC', title='Post-action Win/Loss decoding: 408 trials, 98 samples')
    ax.invert_yaxis()
    ax.axvline(.5, color='black', ls='--', lw=1)
    completion = '; '.join(f'{k}: {v}/{status["requested_permutations"]}' for k,v in status['complete_permutations'].items())
    fig.text(.5, .015, 'Blue: equal-session mean (five seeds for neural models). Gray: session means.\n'
             f'Null completion — {completion}. Exploratory reuse of five recordings.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .09, 1, 1))
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(out/f'baseline.{ext}', dpi=180)
    plt.close(fig)
    lines = ['# Matched post-action Win/Loss baseline', '',
             '408 Action trials; original 98-sample 0..4.9-second window; five recording IDs.', '',
             '| Model | Mean AUROC | SD across model seeds |', '|---|---:|---:|']
    for key, row in summary.iterrows():
        sd = f'{row.sd_across_seeds:.4f}' if pd.notna(row.sd_across_seeds) else 'not applicable'
        lines.append(f'| {names[key]} | {row.mean_auroc:.4f} | {sd} |')
    lines += ['', '## Validation split changes', '',
              'Session-minus-trial validation AUROC changes (paired on test session and seed):', '']
    differences = pd.read_csv(out/'validation_differences.csv')
    for model, rows in differences.groupby('model'):
        lines.append(f'- {model.upper()}: {rows.session_minus_trial_auc.mean():+.4f}')
    lines += ['', '## Inference status', '', completion, '',
              'Only summary columns whose null family has finished contain p-values. '
              'Each null corrects across all seven model/protocol configurations. '
              'These tests assess decoding against their null; numerical model differences '
              'are descriptive and are not tests of superiority.', '',
              'Trial validation fits most trials from four sessions; session validation fits '
              'three sessions and validates on a fourth. Classical references fit four sessions. '
              'Thus cross-model differences also reflect fitting-data availability. '
              'The controlled neural comparison changes the validation split only.', '',
              'Seed SD is not population uncertainty. Circular shifts assume stationarity; '
              'ordinary shuffles assume exchangeability. The full window may include outcome cues, '
              'collection and movement. This is retrospective association, not causal reward specificity.', '']
    old = pd.read_csv(ROOT/'results/metrics/deep_baseline_folds.csv')
    lines += ['## Historical reproduction check', '']
    for new, historical in [('cnn_trial', 'cnn_1d'), ('mlp_trial', 'mlp')]:
        paired = folds[folds.model == new].merge(old[old.model == historical], on=['seed', 'session'])
        if len(paired) != 25:
            raise ValueError('Historical comparison must match all 25 seed/session scores')
        error = float((paired.auc-paired.auroc).abs().max())
        lines.append(f'- {new}: maximum absolute fold difference from saved rounded historical scores = {error:.7f}.')
    (out/'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary.to_string())
    print('\n'+completion)


if __name__ == '__main__':
    main()
