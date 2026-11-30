"""Parallel, durable execution of the already specified CNN permutation suite.

Training, seeds, folds, data and null definitions come from the existing
manifest and are verified before reuse. Workers own distinct null-cache files;
only the parent publishes results/figures. Windows checkpoint replacement is
retried for transient file locks. No scientific protocol is changed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits
import scripts.run_cnn_trial_signal as runner
from src.cnn_trial_signal import TrainingConfig
from src.data import load_all
from src.trial_inference import permutation_index
from src.trial_signal import HISTORY_COLS, TARGETS, build_signal_pairs

STATE = {}


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    """IO-only replacement for the original checkpoint writer."""
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    content = json.dumps(value, indent=2)
    for attempt in range(40):
        try:
            temp.write_text(content, encoding="utf-8")
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(.25)


def verify_manifest(out):
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest["protocol"] != "cnn-trial-v1":
        raise ValueError("Unsupported protocol")
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Cached protocol/data changed: {name}")
    versions = dict(torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__)
    if versions != manifest["versions"]:
        raise ValueError(f"Package versions differ: {versions} != {manifest['versions']}")
    meta, blocks = build_signal_pairs(load_all(ROOT / "data" / "raw"))
    specs = runner.specifications(blocks)
    if json.loads(json.dumps(specs)) != manifest["specs"] or len(meta) != manifest["n_trials"]:
        raise ValueError("Input/specification mismatch")
    if sorted(meta.session.unique().tolist()) != manifest["sessions"] or list(TARGETS) != manifest["targets"]:
        raise ValueError("Session/target mismatch")
    config = TrainingConfig(**manifest["training"])
    if asdict(config) != manifest["training"]:
        raise ValueError("Training configuration mismatch")
    if runner.job_stats(out / "cache/observed.json", specs, manifest["seeds"], manifest["sessions"]) is None:
        raise ValueError("Observed training must be complete before inference")
    return manifest, meta, blocks, specs, config


def init_worker(out_text):
    out = Path(out_text)
    log = (out / "logs" / f"worker_{os.getpid()}.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = log
    print(f"{utc()} initializing worker", flush=True)
    torch.set_num_threads(1)
    print(f"{utc()} torch threads configured", flush=True)
    threadpool_limits(limits=1)
    manifest, meta, blocks, specs, config = verify_manifest(out)
    print(f"{utc()} manifest verified", flush=True)
    groups = meta.session.to_numpy()
    history = meta[[f"prev_{c}" for c in HISTORY_COLS]].to_numpy(dtype=int)
    runner.atomic_json = atomic_json
    STATE.update(out=out, manifest=manifest, meta=meta, blocks=blocks, specs=specs,
                 config=config, groups=groups, history=history)


def execute(task):
    kind, iteration = task
    s = STATE
    specs = [x for x in s["specs"] if x[2]] if kind == "conditional" else s["specs"]
    idx = permutation_index(s["groups"], s["history"], kind,
                            s["manifest"]["permutation_seed"], iteration)
    labels = {t: s["meta"][t].to_numpy(dtype=int)[idx] for t in TARGETS}
    path = s["out"] / "cache" / f"{kind}_{iteration:05d}.json"
    started = time.monotonic()
    runner.run_job(path, specs, s["blocks"], s["history"], labels, s["groups"],
                   s["manifest"]["seeds"], s["config"], float("inf"))
    if runner.job_stats(path, specs, s["manifest"]["seeds"], s["manifest"]["sessions"]) is None:
        raise RuntimeError(f"Incomplete draw after successful job: {task}")
    return dict(kind=kind, iteration=iteration, seconds=time.monotonic()-started, worker_pid=os.getpid())


def refresh_figures(out, log_path):
    commands = [
        [sys.executable, "scripts/make_cnn_trial_figures.py", "--results", str(out)],
        [sys.executable, "scripts/make_prediction_audit.py"],
    ]
    with log_path.open("a", encoding="utf-8") as log:
        for command in commands:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Figure command failed; see {log_path}: {command}")


def main(args):
    out = args.out.resolve()
    torch.set_num_threads(1)
    runner.atomic_json = atomic_json
    manifest, meta, _, specs, _ = verify_manifest(out)
    (out / "logs").mkdir(exist_ok=True)
    lock = out / "inference.lock"
    # Fail rather than accidentally run two supervisors against the same cache.
    with lock.open("x", encoding="utf-8") as stream:
        json.dump(dict(pid=os.getpid(), started_utc=utc()), stream)
    run = dict(pid=os.getpid(), started_utc=utc(), state="running", workers=args.workers,
               requested_permutations=args.n_perm, phases=args.phases,
               controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               completed={}, active=[], completed_this_run=[],
               execution_note="Original run_job/fit_fold; IO retry only; one thread per worker; separate cache file per draw.")
    started = time.monotonic()
    active, finished = {}, 0
    try:
        tasks = []
        for kind in args.phases:
            run["completed"][kind] = 0
            selected = [x for x in specs if x[2]] if kind == "conditional" else specs
            for i in range(args.n_perm):
                path = out / "cache" / f"{kind}_{i:05d}.json"
                if runner.job_stats(path, selected, manifest["seeds"], manifest["sessions"]) is None:
                    tasks.append((kind, i))
                else:
                    run["completed"][kind] += 1
        runner.publish(out, specs, manifest["seeds"], manifest["sessions"], meta, args.n_perm)
        pending = iter(tasks)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(str(out),)) as pool:
            def submit_next():
                task = next(pending, None)
                if task is not None:
                    active[pool.submit(execute, task)] = task
            for _ in range(args.workers):
                submit_next()
            while active:
                done, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
                for future in done:
                    task = active.pop(future)
                    result = future.result()
                    run["completed_this_run"].append(result)
                    run["completed"][task[0]] += 1
                    finished += 1
                    print(f"{utc()} completed {task}; counts={run['completed']}; {result['seconds']/60:.1f} min", flush=True)
                    runner.publish(out, specs, manifest["seeds"], manifest["sessions"], meta, args.n_perm)
                    if args.update_figures and (finished % 5 == 0 or run["completed"][task[0]] == args.n_perm):
                        refresh_figures(out, out / "logs/figures.log")
                    submit_next()
                progress = []
                for kind, iteration in active.values():
                    path = out / "cache" / f"{kind}_{iteration:05d}.json"
                    try:
                        n_fit = len(json.loads(path.read_text())) if path.exists() else 0
                    except (PermissionError, json.JSONDecodeError):
                        n_fit = None
                    expected = (12 if kind == "conditional" else 22) * len(manifest["seeds"]) * len(manifest["sessions"])
                    progress.append(dict(kind=kind, iteration=iteration, completed_fits=n_fit, total_fits=expected))
                run.update(active=progress, updated_utc=utc(), elapsed_seconds=time.monotonic()-started)
                atomic_json(out / "inference_run.json", run)
        runner.publish(out, specs, manifest["seeds"], manifest["sessions"], meta, args.n_perm)
        if args.update_figures:
            refresh_figures(out, out / "logs/figures.log")
        run.update(state="complete", active=[], finished_utc=utc())
    except BaseException as error:
        run.update(state="failed", error=repr(error), finished_utc=utc())
        raise
    finally:
        atomic_json(out / "inference_run.json", run)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/metrics/cnn_trial_signal")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-perm", type=int, default=199)
    ap.add_argument("--phases", nargs="+", choices=["label", "conditional", "circular"],
                    default=["label", "conditional", "circular"])
    ap.add_argument("--update-figures", action="store_true")
    args = ap.parse_args()
    if args.workers < 1 or args.n_perm < 1 or len(set(args.phases)) != len(args.phases):
        ap.error("Positive worker/permutation counts and distinct phases required")
    # Figure scripts currently publish the production report only.
    if args.update_figures and args.out.resolve() != (ROOT / "results/metrics/cnn_trial_signal").resolve():
        ap.error("--update-figures requires the production output directory")
    with threadpool_limits(limits=1):
        main(args)
