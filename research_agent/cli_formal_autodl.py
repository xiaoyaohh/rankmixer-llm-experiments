#!/usr/bin/env python3
"""Run the six-hour Codex CLI comparison with the existing RankMixer evaluator."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
import fcntl
import getpass
import hashlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time

import cli_pilot as cli
from candidate_policy import validate_candidate_sources
from runner import (
    Budget, MIN_FULL_SECONDS, PRIMARY_METRIC, StopRun, TrialFailed, kill_worker,
    log_event, read_sources, run_worker, source_digest, write_diff, write_json, write_sources,
)


HERE = Path(__file__).resolve().parent
UID = 61039
SECONDS = 21600
PREVIOUS_BEST = 0.7937325618198134
BASELINE = cli.PROJECT / "experiments/codex_formal_seed2024/baseline"
WRAPPER = HERE / "sandbox_exec.py"
DATA = cli.PROJECT / "benchmark/tasks/rankmixer_task/environment/datasets/criteo5m/input"


def identifier(value):
    return len(value) == 24 and all(character in "0123456789abcdef" for character in value)


def agent_workspace(reference):
    root = Path(tempfile.mkdtemp(prefix="rankmixer-cli-formal.", dir="/var/lib"))
    os.chown(root, 0, UID)
    root.chmod(0o750)
    home, work, feedback = (root / name for name in ("home", "work", "feedback"))
    for path, owner, mode in ((home, UID, 0o700), (home / ".codex", UID, 0o700),
                              (work, 0, 0o1770), (work / ".tmp", UID, 0o700),
                              (work / ".agents", 0, 0o750), (work / ".codex", 0, 0o750),
                              (feedback, 0, 0o750), (feedback / "best", 0, 0o750),
                              (work / ".gpu_jobs", 0, 0o1770)):
        path.mkdir(mode=0o700)
        os.chown(path, owner, UID)
        path.chmod(mode)
    for name, content in reference.items():
        path = work / name
        path.write_text(content, encoding="utf-8")
        os.chown(path, UID, UID)
        path.chmod(0o644)
    git = ["/usr/bin/git", "-C", str(work), "-c", "core.hooksPath=/dev/null"]
    environment = {"HOME": str(home), "PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1",
                   "GIT_CONFIG_GLOBAL": "/dev/null"}
    for args in (("init", "-q"), ("add", *cli.SOURCE_FILES),
                 ("-c", "user.name=RankMixer baseline", "-c", "user.email=baseline@localhost",
                  "-c", "commit.gpgsign=false", "commit", "-qm", "Original RankMixer")):
        subprocess.run(git + list(args), env=environment, check=True)
    metadata = work / ".git"
    for path in (metadata, *metadata.rglob("*")):
        os.chown(path, 0, UID)
        path.chmod(0o750 if path.is_dir() else 0o640)
    return home, work, feedback


def readable_json(path, value):
    write_json(path, value)
    os.chown(path, 0, UID)
    path.chmod(0o640)


class Comparison:
    def __init__(self, output, work, feedback, baseline, budget):
        self.output, self.work, self.feedback = output, work, feedback
        self.inbox = work / ".gpu_jobs"
        self.baseline, self.budget = baseline, budget
        self.best = baseline.copy()
        self.attempts = []
        self.evaluated = {baseline["source_sha256"]}
        self.active = threading.Event()
        self.revision = 0
        self.publish("running")

    def publish(self, status, *, usage=None, failure=None):
        state = {"status": status, "elapsed_seconds": round(time.monotonic() - self.budget.started, 3),
                 "seconds_remaining": int(self.budget.remaining()), "primary_metric": PRIMARY_METRIC,
                 "baseline_auc": self.baseline["auc"], "best": self.best.copy(),
                 "delta_auc": self.best["auc"] - self.baseline["auc"],
                 "previous_runner_auc": PREVIOUS_BEST, "delta_vs_runner": self.best["auc"] - PREVIOUS_BEST,
                 "trials": self.attempts, "usage": usage, "failure": failure}
        write_json(self.output / "summary.json", state)
        # The historical runner's result is kept outside the agent's workspace.
        public = {name: state[name] for name in ("status", "seconds_remaining", "baseline_auc", "delta_auc")}
        public["best"] = {name: self.best[name] for name in ("id", "auc")}
        public["trials"] = self.attempts[-15:]
        readable_json(self.feedback / "status.json", public)
        for name, content in read_sources(Path(self.best["source"])).items():
            destination = self.feedback / "best" / name
            temporary = destination.with_suffix(".tmp")
            temporary.write_text(content, encoding="utf-8")
            os.chown(temporary, 0, UID)
            temporary.chmod(0o640)
            temporary.replace(destination)

    def report(self, directory, row, status):
        row["status"] = status
        row["seconds_remaining"] = int(self.budget.remaining())
        readable_json(self.feedback / (directory.name + ".json"), row)
        write_json(directory / "outcome.json", row)

    def execute(self, job_id, mode):
        directory = self.output / job_id
        directory.mkdir()
        row = {"id": job_id, "mode": mode, "status": "queued"}
        self.attempts.append(row)
        started = time.monotonic()
        status = "failed"
        checkpoint = directory / "train/output/best.pt"
        try:
            self.budget.check()
            if mode == "full" and self.budget.remaining() < MIN_FULL_SECONDS:
                raise TrialFailed("Insufficient time remains for a full trial and independent evaluation")
            candidate = directory / "source"
            cli.snapshot_source(candidate, self.work)
            source = read_sources(candidate)
            digest = source_digest(source)
            row["source_sha256"] = digest
            if mode == "full" and digest in self.evaluated:
                raise TrialFailed("This exact source already has a verified full score")
            for name, text in source.items():
                compile(text, name, "exec")
            validate_candidate_sources(candidate)
            write_diff(directory / "change.diff", read_sources(Path(self.baseline["source"])), source)
            if mode == "smoke":
                self.report(directory, row, "smoke")
                result = run_worker(candidate, DATA, directory / "smoke", "smoke", self.budget,
                                    sandbox_wrapper=WRAPPER)
                if result.get("steps") != 4:
                    raise TrialFailed("Smoke must complete four CUDA training batches")
                row.update(first_epoch_losses=result["first_epoch_losses"], check_auc=result["best_val_auc"])
                status = "smoke_passed"
                return
            self.report(directory, row, "training")
            train = run_worker(candidate, DATA, directory / "train", "full", self.budget, sandbox_wrapper=WRAPPER)
            if train.get("val_rows") != 500000 or train.get("train_batch_size") != 2048 or len(train.get("epoch_val_auc", ())) != 3:
                raise TrialFailed("Full run did not finish the fixed three-epoch protocol")
            self.report(directory, row, "evaluating")
            evaluation = run_worker(candidate, DATA, directory / "evaluation", "evaluate", self.budget,
                                    sandbox_wrapper=WRAPPER, checkpoint=checkpoint)
            auc = evaluation["best_val_auc"]
            if evaluation["val_rows"] != 500000 or abs(auc - train["best_val_auc"]) > 1e-8:
                raise TrialFailed("Independent AUC did not match training on the full validation split")
            if source_digest(read_sources(candidate)) != digest:
                raise TrialFailed("The candidate snapshot changed during execution")
            self.evaluated.add(digest)
            row.update(full_val_auc=auc, epoch_val_auc=train["epoch_val_auc"],
                       first_epoch_losses=train["first_epoch_losses"], best_epoch=train["best_epoch"],
                       decision="retain" if auc > self.best["auc"] else "revert")
            if row["decision"] == "retain":
                self.best = {"id": job_id, "auc": auc, "source": str(candidate),
                             "checkpoint": str(checkpoint), "source_sha256": digest}
            status = "evaluated"
        except StopRun as error:
            status = "interrupted"
            row["error"] = str(error)
        except (OSError, ValueError, SyntaxError, TrialFailed) as error:
            row["error"] = str(error)[:3000]
        finally:
            if self.best.get("checkpoint") != str(checkpoint):
                checkpoint.unlink(missing_ok=True)
            row["seconds"] = round(time.monotonic() - started, 3)
            self.report(directory, row, status)
            self.revision += 1
            self.publish("running")
            log_event(self.output, "job_finished", **row)
            detail = f" AUC={row['full_val_auc']:.9f} {row['decision']}" if "full_val_auc" in row else ""
            print(f"{job_id} {mode}: {status}{detail}", flush=True)

    @contextmanager
    def serve(self):
        stopped = threading.Event()

        def poll():
            while not stopped.wait(0.25):
                for request in sorted(self.inbox.iterdir()):
                    job_id, mode = request.stem, request.suffix[1:]
                    if mode not in ("smoke", "full") or not identifier(job_id):
                        continue
                    try:
                        request.unlink()
                    except OSError:
                        continue
                    if (self.output / job_id).exists() or stopped.is_set():
                        continue
                    self.active.set()
                    try:
                        print(f"{job_id} {mode}: starting", flush=True)
                        self.execute(job_id, mode)
                    except Exception as error:
                        log_event(self.output, "job_service_error", id=job_id, error=str(error))
                        self.budget.interrupted = True
                        return
                    finally:
                        self.active.clear()

        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join()


def read_events(path, offset):
    with path.open("rb") as file:
        file.seek(offset)
        for line in file:
            try:
                yield json.loads(line)
            except (ValueError, UnicodeError):
                continue


def researcher(comparison, proxy, command, prompt, usage, *, seconds):
    output, work, budget = comparison.output, comparison.work, comparison.budget
    trace = output / "codex.jsonl"
    trace.touch()
    session = None
    failures = 0
    next_prompt = prompt
    while True:
        budget.check()
        if budget.remaining() < MIN_FULL_SECONDS:
            return "insufficient_time_for_full_training"
        args = command + cli.provider_options(proxy.server_port) + ["exec", "--json", "--skip-git-repo-check"]
        if session:
            args += ["resume", session]
        args.append("-")
        env = cli.prepare_environment(work.parent / "home", work)
        env["RANKMIXER_PROXY_TOKEN"] = proxy.token
        offset = trace.stat().st_size
        with (output / "prompt.txt").open("w", encoding="utf-8") as task:
            task.write(next_prompt)
        with (output / "prompt.txt").open("rb") as task, trace.open("ab") as events, \
                (output / "codex.stderr.log").open("ab") as errors:
            process = subprocess.Popen(args, cwd=work, env=env, stdin=task, stdout=events,
                                       stderr=errors, start_new_session=True)
            try:
                while process.poll() is None:
                    budget.check()
                    if budget.remaining() < MIN_FULL_SECONDS and not comparison.active.is_set():
                        return "insufficient_time_for_full_training"
                    time.sleep(0.5)
            finally:
                if process.poll() is None:
                    kill_worker(process)
        for event in read_events(trace, offset):
            if event.get("type") == "thread.started":
                session = event.get("thread_id") or session
            if event.get("type") == "turn.completed":
                usage.update({key: value for key, value in event.get("usage", {}).items()
                              if type(value) is int})
        log_event(output, "codex_turn_finished", status=process.returncode, session=session, usage=dict(usage))
        if process.returncode:
            failures += 1
            if failures >= 5:
                return "cli_failure_limit"
            # A session rejected before any usable turn can be safely started fresh.
            if failures >= 2:
                session = None
            time.sleep(min(failures * 3, budget.remaining()))
        else:
            failures = 0
        while comparison.active.is_set() or any(comparison.inbox.glob("*.full")) or any(comparison.inbox.glob("*.smoke")):
            budget.check()
            time.sleep(1)
        next_prompt = ("继续这次 RankMixer 实验。先读取 GPU 任务状态和刚完成的完整复评，"
                       "根据历史结果选择下一条有依据的改动，避免重复相同源码。"
                       f"总预算 {seconds} 秒，当前约余 {int(budget.remaining())} 秒。"
                       "训练期间避免每秒轮询。任务仍然适用以下说明。\n" + prompt)


def run(output, api_key, check):
    budget = Budget(output, SECONDS if not check else 240)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: setattr(budget, "interrupted", True))
    baseline_path = BASELINE / "run/baseline_best.pt"
    reference = {"numeric_projection.py": (BASELINE / "numeric_projection.py").read_text(encoding="utf-8"),
                 "recipe.py": (HERE / "default_recipe.py").read_text(encoding="utf-8")}
    baseline_dir = output / "baseline"
    baseline_dir.mkdir()
    write_sources(baseline_dir / "source", reference)
    expected = json.loads((BASELINE / "run/result.json").read_text(encoding="utf-8"))["best_val_auc"]
    write_json(output / "config.json", {"budget_seconds": SECONDS if not check else 240, "mode": "check" if check else "formal",
                                         "model": cli.MODEL, "harness": "Codex CLI 0.147.0",
                                         "seed": 2024, "batch_size": 2048, "epochs": 3, "val_rows": 500000,
                                         "worker_sha256": hashlib.sha256((HERE / "worker.py").read_bytes()).hexdigest()})
    baseline_result = run_worker(baseline_dir / "source", DATA, baseline_dir / "evaluation", "evaluate", budget,
                                 sandbox_wrapper=WRAPPER, checkpoint=baseline_path)
    if baseline_result["val_rows"] != 500000 or abs(baseline_result["best_val_auc"] - expected) > 1e-8:
        raise TrialFailed("Original checkpoint did not reproduce its fixed validation AUC")
    baseline = {"id": "baseline", "auc": baseline_result["best_val_auc"], "source_sha256": source_digest(reference),
                "source": str(baseline_dir / "source"), "checkpoint": str(baseline_path)}
    print(f"Baseline independently verified: AUC={baseline['auc']:.9f}", flush=True)
    _, work, feedback = agent_workspace(reference)
    comparison = Comparison(output, work, feedback, baseline, budget)
    command = cli.cli_command(UID)
    program = feedback / "gpu_job.py"
    program.write_bytes((HERE / "cli_gpu_job.py").read_bytes())
    os.chown(program, 0, UID)
    program.chmod(0o640)
    gpu = [str(cli.STAGED_PYTHON), str(program)]
    status, usage, failure = "failed", Counter(), None
    try:
        with comparison.serve():
            if check:
                env = cli.prepare_environment(work.parent / "home", work)
                sandbox = command + ["sandbox", "--", *gpu]
                submitted = subprocess.run(sandbox + ["smoke"], cwd=work, env=env, check=True,
                                           capture_output=True, text=True, timeout=30)
                job_id = json.loads(submitted.stdout)["job_id"]
                while not (feedback / f"{job_id}.json").is_file() or comparison.active.is_set():
                    budget.check()
                    time.sleep(0.25)
                result = subprocess.run(sandbox + ["status", job_id], cwd=work, env=env,
                                        check=True, capture_output=True, text=True, timeout=30)
                if json.loads(result.stdout)["status"] != "smoke_passed":
                    raise TrialFailed(f"CLI GPU smoke did not pass: {result.stdout}")
                status = "preflight_passed"
            else:
                prompt = (HERE / "cli_formal_task.md").read_text(encoding="utf-8")
                prompt += f"\n\nGPU 命令 `{shlex.join(gpu)}`。命令需在当前工作目录执行。\n"
                prompt += f"如 Git 提示 ownership 检查，请使用 `git -c safe.directory={work} diff --no-ext-diff`。\n"
                prompt += "\n已有原版观测和早期实验：\n" + (HERE / "baseline_evidence.txt").read_text(encoding="utf-8")
                print("Codex CLI session started", flush=True)
                with ThreadingHTTPServer(("127.0.0.1", 0), cli.ModelProxy) as proxy:
                    proxy.token, proxy.api_key = secrets.token_urlsafe(32), api_key
                    with cli.serving(proxy):
                        status = researcher(comparison, proxy, command, prompt, usage, seconds=SECONDS)
    except StopRun as error:
        status = str(error)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        failure = str(error)
        print(f"Run failed: {failure}", file=sys.stderr, flush=True)
    finally:
        comparison.publish(status, usage=dict(usage), failure=failure)
    best = comparison.best
    print(f"Final selected {best['id']}, AUC={best['auc']:.9f}; reason={status}", flush=True)
    return int(status in ("failed", "cli_failure_limit"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() != 0:
        parser.error("Run from the AutoDL root terminal")
    cli.require_cli()
    if len(subprocess.check_output(["/usr/bin/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip()):
        parser.error("GPU is already running a compute process")
    api_key = None
    if args.run:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            if not sys.stdin.isatty():
                parser.error("Set DEEPSEEK_API_KEY or use a terminal for hidden key entry")
            api_key = getpass.getpass("DeepSeek API key: ").strip()
        if not api_key:
            parser.error("An API key is required")
    parent = cli.PROJECT / "experiments"
    parent.mkdir(parents=True, exist_ok=True)
    lock = (parent / ".cli_formal.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("A CLI benchmark or preflight is already running")
    label = "cli_formal" if args.run else "cli_formal_check"
    output = parent / f"{label}_{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(3)}"
    output.mkdir(mode=0o700)
    if args.run:
        pid = os.fork()
        if pid:
            (output / "pid").write_text(f"{pid}\n")
            print(f"PID: {pid}\nResults: {output}\nFollow: tail -n 20 -F {output}/controller.log\nStop: touch {output}/STOP")
            return 0
        os.setsid()
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        with (output / "controller.log").open("ab", buffering=0) as log, open(os.devnull, "rb") as no_input:
            for source, target in ((no_input.fileno(), 0), (log.fileno(), 1), (log.fileno(), 2)):
                os.dup2(source, target)
    print(f"Results: {output}", flush=True)
    try:
        status = run(output, api_key, args.check)
    except (OSError, ValueError, RuntimeError, StopRun, TrialFailed) as error:
        write_json(output / "summary.json", {"status": "failed", "failure": str(error)})
        print(f"Run initialization failed: {error}", file=sys.stderr, flush=True)
        status = 1
    (output / "exit_code").write_text(f"{status}\n")
    lock.close()
    return status


if __name__ == "__main__":
    raise SystemExit(main())
