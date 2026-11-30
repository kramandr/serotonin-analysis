"""Fixed old-data CNN suite with resumable, statistic-matched nulls.

Default: five-seed observed results. Add --phase label,conditional,circular
for inference (or --phase all). --budget-minutes bounds each invocation;
rerunning resumes after the last completed seed/session fit. This can be a
long CPU job: one null draw repeats the complete five-seed training protocol.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_limits

from src.cnn_trial_signal import TrainingConfig, fit_fold, session_split
from src.data import TIME, load_all
from src.trial_inference import (history_strata, paired_session_interval,
                                 permutation_index, permutation_p)
from src.trial_signal import CURRENT_PRE, FULL, HISTORY_COLS, TARGETS, build_signal_pairs


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def specifications(blocks):
    return [("behaviour_only", "none", True)] + [
        (name + ("+behaviour" if history else ""), name, history)
        for name in blocks for history in (False, True)]


def run_job(path, specs, blocks, history, labels, groups, seeds, config, deadline,
            observed=False):
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {(r["model"], r["target"], r["seed"], r["session"]) for r in rows}
    for name, feature, use_history in specs:
        for target, y in labels.items():
            for seed in seeds:
                for session in sorted(np.unique(groups)):
                    key = (name, target, seed, str(session))
                    if key in done:
                        continue
                    if time.monotonic() >= deadline:
                        return False
                    parts = blocks.get(feature, ())
                    h = history if use_history else np.empty((len(groups), 0))
                    result = fit_fold(parts, h, y, groups, session, seed, config)
                    if not observed:
                        result.pop("scores")
                        result.pop("test_indices")
                    rows.append(dict(model=name, target=target, seed=seed,
                                     session=str(session), **result))
                    atomic_json(path, rows)
                    print(f"{path.stem}: {len(rows)}/{len(specs)*len(labels)*len(seeds)*len(np.unique(groups))} "
                          f"{name} {target} seed={seed} test={session} AUC={result['auc']:.3f}", flush=True)
    return True


def job_stats(path, specs, seeds, sessions):
    if not path.exists():
        return None
    rows = pd.DataFrame(json.loads(path.read_text()))
    expected = {(name, target, seed, session) for name, _, _ in specs
                for target in TARGETS for seed in seeds for session in sessions}
    actual = list(rows[["model", "target", "seed", "session"]].itertuples(index=False, name=None))
    if len(actual) != len(set(actual)) or not set(actual) <= expected:
        raise ValueError(f"Unexpected/duplicate cache records in {path}")
    if set(actual) != expected:
        return None
    if not np.isfinite(rows.auc).all():
        raise ValueError(f"Non-finite AUC in {path}")
    return rows.groupby(["model", "target"]).auc.mean(), rows


def publish(out, specs, seeds, sessions, meta, requested):
    observed = job_stats(out / "cache" / "observed.json", specs, seeds, sessions)
    status = {"observed_complete": observed is not None, "requested_permutations": requested,
              "complete_permutations": {}}
    if observed is None:
        atomic_json(out / "status.json", status)
        return
    means, folds = observed
    folds.drop(columns=["scores", "test_indices"]).to_csv(out / "folds.csv", index=False)
    preds = []
    for row in folds.to_dict("records"):
        p = meta.iloc[row["test_indices"]][["session", "row_in_file", "previous_row_in_file"]].copy()
        p["model"], p["target"], p["seed"] = row["model"], row["target"], row["seed"]
        p["score"] = row["scores"]
        p["label"] = meta.iloc[row["test_indices"]][row["target"]].to_numpy(dtype=int)
        preds.append(p)
    pd.concat(preds, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    summary = means.rename("auc").reset_index()
    seed_means = folds.groupby(["model", "target", "seed"]).auc.mean()
    seed_stats = seed_means.groupby(["model", "target"]).agg(seed_sd="std", seed_min="min", seed_max="max")
    summary = summary.merge(seed_stats.reset_index(), on=["model", "target"])
    summary["n_trials"], summary["n_seeds"] = len(meta), len(seeds)
    summary.to_csv(out / "summary.csv", index=False)
    session_means = folds.groupby(["model", "target", "session"]).auc.mean()
    deltas = []
    comparisons = [(name, "behaviour_only") for name, _, h in specs if h and name != "behaviour_only"]
    comparisons += [("previous_full+current_full", "current_full"),
                    ("previous_full+current_pre", "current_pre"),
                    ("previous_full+current_full+behaviour", "current_full+behaviour"),
                    ("previous_full+current_pre+behaviour", "current_pre+behaviour")]
    for model, reference in comparisons:
        for target in TARGETS:
            diff = session_means.loc[(model, target)] - session_means.loc[(reference, target)]
            low, high = paired_session_interval(diff.to_numpy())
            deltas.append(dict(model=model, reference=reference, target=target,
                               delta_auc=diff.mean(), descriptive_low=low, descriptive_high=high,
                               sessions_positive=int((diff > 0).sum()),
                               **{f"delta_session_{s}": diff.loc[s] for s in sessions}))
    pd.DataFrame(deltas).to_csv(out / "paired_deltas.csv", index=False)
    for kind in ("label", "conditional", "circular"):
        used = [s for s in specs if s[2]] if kind == "conditional" else specs
        keys = [(name, target) for name, _, _ in used for target in TARGETS
                if kind != "conditional" or name != "behaviour_only"]
        values, ids = [], []
        for iteration in range(requested):
            result = job_stats(out / "cache" / f"{kind}_{iteration:05d}.json", used, seeds, sessions)
            if result is None:
                continue
            stat, _ = result
            values.append([stat.loc[k] - (stat.loc[("behaviour_only", k[1])] if kind == "conditional" else 0)
                           for k in keys])
            ids.append(iteration)
        obs = np.array([means.loc[k] - (means.loc[("behaviour_only", k[1])] if kind == "conditional" else 0)
                        for k in keys])
        frame = pd.DataFrame(keys, columns=["model", "target"])
        frame["statistic"], frame["n_permutations"] = obs, len(values)
        frame["p_uncorrected"], frame["p_fwer"] = np.nan, np.nan
        null = np.asarray(values).reshape(-1, len(keys))
        if len(null):
            frame["p_uncorrected"], frame["p_fwer"] = permutation_p(obs, null)
        frame["requested_complete"] = len(values) == requested and requested > 0
        frame.to_csv(out / f"{kind}_tests.csv", index=False)
        np.save(out / f"{kind}_null.npy", null)
        atomic_json(out / f"{kind}_null_columns.json", dict(columns=keys, iterations=ids))
        status["complete_permutations"][kind] = len(values)
    atomic_json(out / "status.json", status)


def main(args):
    start = time.monotonic()
    deadline = start + args.budget_minutes * 60 if args.budget_minutes else float("inf")
    meta, blocks = build_signal_pairs(load_all(ROOT / "data" / "raw"))
    groups = meta.session.to_numpy()
    sessions = sorted(np.unique(groups).tolist())
    history = meta[[f"prev_{c}" for c in HISTORY_COLS]].to_numpy(dtype=int)
    labels = {t: meta[t].to_numpy(dtype=int) for t in TARGETS}
    specs = specifications(blocks)
    config = TrainingConfig(epochs=args.epochs)
    files = [Path(__file__), ROOT / "src" / "cnn_trial_signal.py", ROOT / "src" / "trial_signal.py",
             ROOT / "src" / "trial_inference.py", ROOT / "src" / "data.py", ROOT / "src" / "operator_model.py"]
    files += sorted((ROOT / "data" / "raw").glob("*Channel_1_Event_470.csv"))
    manifest = dict(protocol="cnn-trial-v1", training=asdict(config), seeds=args.seeds,
                    permutation_seed=args.permutation_seed, sessions=sessions, n_trials=len(meta),
                    specs=specs, targets=list(TARGETS), history_columns=HISTORY_COLS,
                    pre_times=TIME[CURRENT_PRE.indices()].tolist(), full_times=TIME[FULL.indices()].tolist(),
                    versions=dict(torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__),
                    sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    limitations=["Exploratory reuse of five old sessions; not independent replication.",
                                 "Current full is retrospective; previous-full temporal availability unverified.",
                                 "Label/conditional nulls assume exchangeability; circular assumes stationarity.",
                                 "FWER separately covers 22 overall tests and 10 conditional gain tests; not historical analyses.",
                                 "Paired session bootstrap ranges are descriptive; LOSO fits share training data."])
    # JSON-normalise tuples before comparing with a prior run.
    manifest = json.loads(json.dumps(manifest))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cache").mkdir(exist_ok=True)
    path = args.out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Data/code/config differs from cached run; use a new --out directory")
    atomic_json(path, manifest)
    split_rows = []
    for session in sessions:
        fit, val, test = session_split(groups, session)
        for role, idx in (("fit", fit), ("validation", val), ("test", test)):
            for i in idx:
                split_rows.append(dict(outer_test=session, role=role, pair_index=int(i),
                                       session=groups[i], row_in_file=int(meta.row_in_file.iloc[i]),
                                       previous_row_in_file=int(meta.previous_row_in_file.iloc[i])))
    pd.DataFrame(split_rows).to_csv(args.out / "splits.csv", index=False)
    meta[["session", "row_in_file", "previous_row_in_file", *TARGETS,
          *[f"prev_{c}" for c in HISTORY_COLS], "stay_choice", "stay_wheel"]].to_csv(args.out / "pairs.csv", index=False)
    strata = history_strata(groups, history)
    audit = []
    for target, y in labels.items():
        for stratum in np.unique(strata):
            yy = y[strata == stratum]
            audit.append(dict(target=target, stratum=stratum, n=len(yy), n_positive=int(yy.sum()),
                              labels_can_change=len(np.unique(yy)) > 1))
    pd.DataFrame(audit).to_csv(args.out / "conditional_strata.csv", index=False)
    observed_done = run_job(args.out / "cache" / "observed.json", specs, blocks, history,
                            labels, groups, args.seeds, config, deadline, observed=True)
    phases = ["label", "conditional", "circular"] if args.phase == "all" else args.phase.split(",")
    if observed_done:
        for kind in phases:
            if kind == "observed":
                continue
            used = [s for s in specs if s[2]] if kind == "conditional" else specs
            for iteration in range(args.n_perm):
                idx = permutation_index(groups, history, kind, args.permutation_seed, iteration)
                permuted = {t: y[idx] for t, y in labels.items()}
                complete = run_job(args.out / "cache" / f"{kind}_{iteration:05d}.json",
                                   used, blocks, history, permuted, groups, args.seeds, config, deadline)
                if not complete:
                    break
            if time.monotonic() >= deadline:
                break
    publish(args.out, specs, args.seeds, sessions, meta, args.n_perm)
    print(f"Saved progress in {args.out}; elapsed {(time.monotonic()-start)/60:.1f} minutes", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="observed")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--n-perm", type=int, default=199)
    ap.add_argument("--permutation-seed", type=int, default=2809)
    ap.add_argument("--budget-minutes", type=float, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "metrics" / "cnn_trial_signal")
    args = ap.parse_args()
    if (args.epochs < 1 or args.n_perm < 0 or len(set(args.seeds)) != len(args.seeds)
            or min(args.seeds) < 0 or args.permutation_seed < 0
            or (args.budget_minutes is not None and args.budget_minutes <= 0)
            or not set(args.phase.split(",")) <= {"observed", "label", "conditional", "circular", "all"}
            or ("all" in args.phase.split(",") and args.phase != "all")):
        ap.error("Invalid phase, seeds, epochs, permutation count or time budget")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main(args)
