"""Replicate the three frozen RankMixer models and run a two-factor ablation."""

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from runner import Budget, StopRun, TrialFailed, read_sources, run_worker, source_digest, write_json, write_sources


HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("RANKMIXER_PROJECT", HERE.parent)).expanduser().resolve()
DATA = PROJECT / "benchmark/tasks/rankmixer_task/environment/datasets/criteo5m/input"
SEED = 2025
VARIANTS = ("baseline", "runner_best", "cli_best", "features_only", "recipe_only")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_retry(stage):
    if stage.exists():
        stage.rename(stage.with_name(f"{stage.name}_partial_{datetime.now():%Y%m%d_%H%M%S_%f}"))


def full_protocol(result):
    return (result.get("mode") == "full" and result.get("device") == "cuda"
            and result.get("seed") == SEED and result.get("val_rows") == 500000
            and result.get("train_batch_size") == 2048 and result.get("steps") == 5862
            and [item["epoch"] for item in result.get("epoch_val_auc", ())] == [1, 2, 3])


def stage_run(source, stage, mode, budget, *, checkpoint=None):
    prepare_retry(stage)
    return run_worker(source, DATA, stage, mode, budget, sandbox_wrapper=HERE / "sandbox_exec.py",
                      checkpoint=checkpoint, seed=SEED)


def execute(output):
    output.mkdir(mode=0o700, exist_ok=True)
    frozen = load_json(HERE / "frozen_config.json")
    if tuple(frozen["variants"]) != VARIANTS:
        raise TrialFailed("Unexpected variant list")
    config = {**frozen, "seed": SEED, "batch_size": 2048, "epochs": 3, "validation_rows": 500000,
              "data_root": str(DATA), "worker_files": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                for name in ("worker.py", "runner.py", "sandbox_exec.py", "candidate_policy.py")}}
    config_path = output / "config.json"
    if config_path.exists() and load_json(config_path) != config:
        raise TrialFailed("The frozen protocol differs from the existing run")
    write_json(config_path, config)
    for name in VARIANTS:
        source = read_sources(HERE / "sources" / name)
        if source_digest(source) != frozen["variants"][name]["source_sha256"]:
            raise TrialFailed(f"Frozen source mismatch: {name}")
        directory = output / name
        directory.mkdir(exist_ok=True)
        if not (directory / "source").exists():
            write_sources(directory / "source", source)
        elif source_digest(read_sources(directory / "source")) != source_digest(source):
            raise TrialFailed(f"Existing variant source mismatch: {name}")

    budget = Budget(output, 4 * 3600)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: setattr(budget, "interrupted", True))
    records = {}

    def publish(status, current=None, error=None):
        report = {"status": status, "current": current, "seed": SEED, "results": records, "error": error}
        if len(records) == len(VARIANTS):
            auc = {name: records[name]["auc"] for name in VARIANTS}
            report["deltas"] = {"runner_vs_baseline": auc["runner_best"] - auc["baseline"],
                                "cli_vs_baseline": auc["cli_best"] - auc["baseline"],
                                "cli_vs_runner": auc["cli_best"] - auc["runner_best"],
                                "features_only_vs_baseline": auc["features_only"] - auc["baseline"],
                                "recipe_only_vs_baseline": auc["recipe_only"] - auc["baseline"],
                                "interaction": auc["cli_best"] - auc["features_only"] - auc["recipe_only"] + auc["baseline"]}
        write_json(output / "summary.json", report)

    current = None
    try:
        for name in VARIANTS:
            current = name
            directory = output / name
            if (directory / "final.json").is_file():
                records[name] = load_json(directory / "final.json")
                if records[name].get("source_sha256") != frozen["variants"][name]["source_sha256"]:
                    raise TrialFailed(f"Existing result digest mismatch: {name}")
                continue
            publish("smoke_testing", current=name)
            stage = directory / "smoke"
            file = stage / "output/result.json"
            result = load_json(file) if file.is_file() else stage_run(directory / "source", stage, "smoke", budget)
            if result.get("seed") != SEED or result.get("steps") != 4 or result.get("device") != "cuda":
                raise TrialFailed(f"Invalid smoke result: {name}")
            print(f"{name}: CUDA smoke passed", flush=True)

        for name in VARIANTS:
            if name in records:
                continue
            current = name
            directory = output / name
            source = directory / "source"
            stage = directory / "train"
            file, checkpoint = (stage / "output" / item for item in ("result.json", "best.pt"))
            publish("training", current=name)
            print(f"{name}: starting full training (seed {SEED})", flush=True)
            train = load_json(file) if file.is_file() and checkpoint.is_file() else stage_run(source, stage, "full", budget)
            if not full_protocol(train) or not checkpoint.is_file():
                raise TrialFailed(f"Incomplete fixed training protocol: {name}")
            publish("verifying", current=name)
            checked = stage_run(source, directory / "evaluation", "evaluate", budget, checkpoint=checkpoint)
            auc = checked["best_val_auc"]
            if (checked["val_rows"] != 500000 or train["best_epoch"] != checked["best_epoch"]
                    or abs(auc - train["best_val_auc"]) > 1e-8):
                raise TrialFailed(f"Independent checkpoint AUC mismatch: {name}")
            row = {"auc": auc, "best_epoch": checked["best_epoch"], "checkpoint": str(checkpoint),
                   "epoch_val_auc": train["epoch_val_auc"], "train_seconds": train["elapsed_seconds"],
                   "evaluation_seconds": checked["elapsed_seconds"],
                   "source_sha256": frozen["variants"][name]["source_sha256"]}
            write_json(directory / "final.json", row)
            records[name] = row
            publish("running")
            print(f"{name}: independently verified AUC={auc:.12f}", flush=True)
        publish("complete")
        print("All five variants independently verified.", flush=True)
        return 0
    except (StopRun, TrialFailed, OSError, ValueError, KeyError) as error:
        publish("stopped" if isinstance(error, StopRun) else "failed", current=current, error=str(error))
        print(f"Stopped at {current}: {error}", flush=True)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if os.geteuid() != 0:
        parser.error("Run as the AutoDL root account")
    (PROJECT / "experiments").mkdir(parents=True, exist_ok=True)
    lock = PROJECT / "experiments/.seed2025_replication.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
        if gpu.strip():
            parser.error("GPU already has an active compute process")
        return execute(args.output_dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
