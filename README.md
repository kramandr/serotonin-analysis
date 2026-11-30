# Trial-level decoding of striatal serotonin photometry

Code and saved aggregate results for the fluorescence classification analyses
(Q1) in *Analysis of trial-level information in striatal serotonin photometry*.
Targets are trial outcome, supplied choice preference, and subsequent switching
of complete wheel/rotation choice.

## Inspect the results

Use Python 3.12.8. From this directory:

```sh
python -m venv .venv
# Activate .venv, then:
python -m pip install -r requirements-dev.txt
python scripts/verify_release.py
python scripts/export_manuscript.py
python scripts/figures/plot_initial_outcome_manuscript.py
python scripts/figures/plot_saline_dls_subtracted_windows.py
python -m pytest -q
jupyter lab notebooks
```

Verification, table exports and figure scripts use included aggregate scores;
they do not fit models or require raw data. Tables retain unrounded values in
`results/manuscript/`; figures are written to `results/figures/`.

| Location | Contents |
|---|---|
| `src/` | Original loaders, representations, architectures and fitting routines |
| `scripts/run_*.py` | Original analysis runners and required helpers |
| `scripts/figures/` | Scripts used for manuscript Figures 1 and 2 |
| `notebooks/` | Three concise, read-only views of the saved classification results |
| `tests/` | Synthetic-data checks for splitting, preprocessing, architectures and resume behavior |
| `results/metrics/` | Saved summaries, per-mouse and scalar per-fold scores; initial completed null distributions |
| `provenance/` | File hashes, original manifests, amendments and manuscript-to-code mapping |
| `data/processed/` | Immutable input inventory: filenames, counts and SHA-256 checksums |

`provenance/manuscript_map.csv` maps each Q1 figure, table and result to its runner
and evidence. `verify_release.py` checks the supplied draft's Figure 1, Figure 2,
Tables 2, 3 and 6, and the reported switching AUROC range at three decimals.

## Analysis specification

The initial DLS dataset contains 408 Action trials in five recordings. The later
dataset contains five mice under saline/citalopram 5/citalopram 10 mg/kg, with
441/499/386 Actions and 252/251/212 Collections. DLS/DMS and 470/410/subtracted
views represent the same trials. Collection traces pair with the preceding
Action; rewarded saline collections contain 190 trials.

Classical models fit four mice and test the fifth. Neural session-validation
models fit three, use the next sorted mouse cyclically for early stopping, and
test the fifth. Seeds 0–4 are averaged within mouse before equal-mouse summaries.
The initial suite also retains its separately labeled trial-validation variants.

The five model families are mean-amplitude logistic regression, standardized
20-component PCA logistic regression, gradient boosting of 14 trace descriptors,
MLP, and temporal CNN. The CNN encoder is Conv1d(1,32,5,2,2), BatchNorm, ReLU,
elementwise Dropout(0.3), Conv1d(32,17,5,2,2), BatchNorm, ReLU, and adaptive average
pooling to 16 positions. Its head uses dropout, Linear(272,20), ReLU, Linear(20,2).
For multiple traces, the CNN shares encoder weights across separate calls and
concatenates encodings; the block MLP uses a separate 84-unit encoder per trace.
Neural fitting uses Adam, learning rate 0.001, weight decay 0.01, batch size 32,
up to 60 epochs, patience 15, and gradient clipping at 1. The source retains
suite-specific initialization, validation and checkpoint behavior.

Action outcome/preference windows are `[0,98)`, `[100,198)` and `[0,200)`.
Collection Table 3 uses `[80,180)`, `[100,200)` and `[0,500)`.

**Draft correction needed:** switching's `current_pre` is `[0,100)` (100 samples,
approximately -5 to -0.04 s), whereas the draft describes all pre-action inputs
as 98 samples. This implementation is preserved. Switching uses consecutive
observed Actions within a recording; preceding full traces can overlap the next
choice.

## Refit with the original inputs

Raw recordings, per-trial predictions, training caches and checkpoints are not
included. Restore the original filenames under `data/raw/` and
`data/pharmacology/`, as listed in the inventory. Original CSV exports have seven
label fields and one bracketed signal field; retain their labels and supplied
subtracted signals. Do not change the inventory or normalize/reprocess exports.
The inventory also retains metadata for other datasets because its complete file
hash is referenced by the original runs.

Run the following in a separate working copy with the original inputs. These
commands perform substantial CPU fitting and regenerate historical outputs:

```sh
python scripts/run_winloss_baseline.py --phase observed
python scripts/run_matched_neural_prepost.py
python scripts/run_presentation_experiments.py --include-cnn
python scripts/run_saline_cnn_prepost.py
python scripts/run_pharmacology_winloss.py --workers 4
python scripts/run_pharmacology_winloss_full.py --workers 4
python scripts/run_saline_switch_cnn.py --workers 4
python scripts/run_pharmacology_switching.py --workers 4
python scripts/run_pharmacology_preference.py --workers 4
python scripts/run_collection_windows.py --workers 4
```

The first six steps preserve the earlier saline outcome fits reused by later
runners; saline switching fits are similarly reused.
The initial completed 199-draw label/circular nulls can be refitted separately with
`python scripts/run_winloss_nulls.py --workers 4 --n-perm 199`. 
