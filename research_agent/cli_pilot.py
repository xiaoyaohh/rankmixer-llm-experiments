#!/usr/bin/env python3
"""Start one Codex CLI pilot and expose only the fixed RankMixer smoke job."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import getpass
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import shutil
import stat
import subprocess
import sys
import threading
import time


PILOT = Path(__file__).resolve().parent.parent
WORK = PILOT / "work"
PROJECT = Path(os.environ.get("RANKMIXER_PROJECT", Path(__file__).resolve().parent.parent)).expanduser().resolve()
RUNTIME = Path("/var/lib/rankmixer-research-runtime")
CLI = Path(os.environ.get("RANKMIXER_CODEX_BIN") or shutil.which("codex") or "/usr/local/bin/codex").expanduser().resolve()
PYTHON = str(Path(os.environ.get("RANKMIXER_PYTHON", sys.executable)).expanduser().resolve())
STAGED_PYTHON = RUNTIME / "python/bin" / Path(PYTHON).name
MODEL = "deepseek-flash"
UID = 61038
SOURCE_FILES = ("numeric_projection.py", "recipe.py")


def snapshot_source(destination, workspace=WORK):
    destination.mkdir()
    digest = hashlib.sha256()
    for name in SOURCE_FILES:
        fd = os.open(workspace / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 256_000:
                raise ValueError(f"Expected a Python source file: {name}")
            data = source.read(256_001)
            if len(data) != info.st_size:
                raise ValueError(f"Source changed during capture: {name}")
        (destination / name).write_bytes(data)
        digest.update(name.encode() + b"\0" + data + b"\0")
    return digest.hexdigest()


class SmokeWorker:
    def __init__(self, directory, data):
        self.directory = directory
        self.data = data
        self.next_job = 1

    def run(self):
        log_path = None
        try:
            job = self.directory / f"smoke_{self.next_job:03d}"
            self.next_job += 1
            job.mkdir()
            digest = snapshot_source(job / "source")
            (job / "source_sha256").write_text(digest + "\n")
            log_path = job / "worker.log"
            search = PROJECT / "research_agent"
            with log_path.open("wb") as log:
                process = subprocess.Popen(
                    [str(search / "sandbox_exec.py"), PYTHON, "-u", str(search / "worker.py"),
                     "--candidate", str(job / "source"), "--data-root", self.data,
                     "--output", str(job / "output"), "--mode", "smoke"],
                    env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
                try:
                    status = process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise RuntimeError("GPU smoke timed out")
            if status:
                raise RuntimeError(f"GPU smoke failed with status {status}")
            result = json.loads((job / "output/result.json").read_text())
            if result["device"] != "cuda" or result["steps"] != 4:
                raise RuntimeError("Expected four CUDA training steps")
            reply = {"ok": True, "log": str(log_path), "source_sha256": digest, "result": result}
        except (OSError, ValueError, RuntimeError) as error:
            reply = {"ok": False, "error": str(error)}
        if log_path and log_path.is_file():
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 4000))
                reply["log_tail"] = log.read().decode(errors="replace")
        return reply


@contextmanager
def smoke_jobs(worker):
    inbox = WORK / f".gpu_{secrets.token_hex(8)}"
    inbox.mkdir(mode=0o700)
    os.chown(inbox, 0, UID)
    inbox.chmod(0o1770)
    stopped = threading.Event()

    def poll():
        while not stopped.wait(0.2):
            for request in inbox.glob("*.request"):
                token = request.stem
                if len(token) != 32 or any(character not in "0123456789abcdef" for character in token):
                    continue
                if (inbox / f"{token}.reply").exists():
                    continue
                try:
                    request.unlink()
                except OSError:
                    continue
                result = worker.run()
                partial = inbox / f".result_{secrets.token_hex(16)}"
                with partial.open("x", encoding="utf-8") as file:
                    json.dump(result, file, ensure_ascii=False)
                partial.chmod(0o644)
                partial.replace(inbox / f"{token}.reply")
                if stopped.is_set():
                    break

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield inbox
    finally:
        stopped.set()
        thread.join()


class ModelProxy(BaseHTTPRequestHandler):
    def log_message(self, *_):
        return

    def do_POST(self):
        if self.path != "/responses" or not hmac.compare_digest(
            self.headers.get("Authorization", ""), f"Bearer {self.server.token}"
        ):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16 * 1024**2:
                raise ValueError("invalid request length")
            data = self.rfile.read(size)
            request = json.loads(data)
            if not isinstance(request, dict) or request.get("model") != MODEL:
                raise ValueError("unexpected model")
        except (ValueError, OSError):
            self.send_error(400)
            return
        upstream = http.client.HTTPSConnection("api.deepseek.com", timeout=120)
        try:
            upstream.request("POST", "/responses", body=data, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.server.api_key}",
            })
            response = upstream.getresponse()
        except (OSError, http.client.HTTPException):
            upstream.close()
            self.send_error(502, "DeepSeek connection failed")
            return
        try:
            self.send_response(response.status)
            self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
            self.end_headers()
            while chunk := response.read1(65_536):
                self.wfile.write(chunk)
        except (OSError, http.client.HTTPException):
            pass
        finally:
            upstream.close()


@contextmanager
def serving(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def smoke_client(inbox):
    token = secrets.token_hex(16)
    (inbox / f"{token}.request").touch(exist_ok=False)
    reply_path = inbox / f"{token}.reply"
    deadline = time.monotonic() + 135
    while not reply_path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("No GPU smoke result was published")
        time.sleep(0.25)
    reply = json.loads(reply_path.read_text(encoding="utf-8"))
    print(json.dumps(reply, ensure_ascii=False, indent=2))
    return 0 if reply["ok"] else 1


def cli_command(uid=UID):
    return ["/usr/bin/setpriv", "--reuid", str(uid), "--regid", str(uid),
            "--clear-groups", "--no-new-privs", str(CLI), "--enable", "use_legacy_landlock",
            "-c", 'sandbox_mode="workspace-write"', "-c", 'approval_policy="never"',
            "-c", "sandbox_workspace_write.exclude_slash_tmp=true",
            "-c", "sandbox_workspace_write.exclude_tmpdir_env_var=true",
            "-c", 'web_search="disabled"', "-c", 'shell_environment_policy.inherit="core"',
            "-c", 'shell_environment_policy.exclude=["RANKMIXER_PROXY_TOKEN"]']


def require_cli():
    if not CLI.is_file() or not os.access(CLI, os.X_OK):
        raise RuntimeError("Set RANKMIXER_CODEX_BIN to the Codex CLI 0.147.0 executable")
    version = subprocess.check_output([str(CLI), "--version"], text=True, timeout=10).strip()
    if not version.split() or version.split()[-1] != "0.147.0":
        raise RuntimeError("This frozen harness requires Codex CLI 0.147.0")


def prepare_environment(home=PILOT / "home", workspace=WORK):
    return {"HOME": str(home), "CODEX_HOME": str(home / ".codex"),
            "PATH": "/usr/bin:/bin", "SHELL": "/bin/bash", "LANG": "C.UTF-8",
            "TMPDIR": str(workspace / ".tmp"), "PYTHONDONTWRITEBYTECODE": "1",
            "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory",
            "GIT_CONFIG_VALUE_0": str(workspace)}


def provider_options(port):
    return ["-c", f'model="{MODEL}"', "-c", 'model_provider="deepseek"',
            "-c", 'model_providers.deepseek.name="DeepSeek"',
            "-c", f'model_providers.deepseek.base_url="http://127.0.0.1:{port}"',
            "-c", 'model_providers.deepseek.wire_api="responses"',
            "-c", 'model_providers.deepseek.env_key="RANKMIXER_PROXY_TOKEN"']


def launch(output, api_key):
    environment = prepare_environment()
    manifest = json.loads((RUNTIME / "manifest.json").read_text())
    command = cli_command()
    with smoke_jobs(SmokeWorker(output, manifest["source_data"])) as inbox:
        smoke = [str(STAGED_PYTHON), str(Path(__file__).resolve()), "--smoke", str(inbox)]
        if not api_key:
            return subprocess.run(command + ["sandbox", "--", *smoke],
                                  cwd=WORK, env=environment, check=False).returncode
        with ThreadingHTTPServer(("127.0.0.1", 0), ModelProxy) as proxy:
            proxy.token = secrets.token_urlsafe(32)
            proxy.api_key = api_key
            environment["RANKMIXER_PROXY_TOKEN"] = proxy.token
            command += provider_options(proxy.server_port) + ["exec", "--json", "--skip-git-repo-check", "-"]
            brief = Path(__file__).with_name("cli_pilot_task.md").read_text(encoding="utf-8")
            prompt = brief + "\nGPU 短测命令是 `" + " ".join(smoke) + "`。\n"
            with serving(proxy), (output / "codex.jsonl").open("w") as trace, \
                    (output / "codex.stderr.log").open("w") as errors:
                try:
                    result = subprocess.run(command, cwd=WORK, env=environment, input=prompt,
                                            text=True, stdout=trace, stderr=errors, timeout=1200)
                except subprocess.TimeoutExpired:
                    print("Pilot exceeded its 20-minute duration.", file=sys.stderr)
                    return 124
            return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--run", action="store_true")
    flags.add_argument("--smoke", type=Path)
    args = parser.parse_args()
    if args.smoke:
        return smoke_client(args.smoke)
    if sys.platform != "linux" or os.geteuid() != 0:
        parser.error("Use the root JupyterLab terminal to start the supervisor")
    require_cli()
    api_key = None
    if args.run:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            if not sys.stdin.isatty():
                parser.error("Set DEEPSEEK_API_KEY or use a terminal for hidden key entry")
            api_key = getpass.getpass("DeepSeek API key: ").strip()
        if not api_key:
            parser.error("An API key is required")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (PROJECT / "experiments").mkdir(parents=True, exist_ok=True)
    output = PROJECT / "experiments" / f"cli_pilot_{stamp}_{secrets.token_hex(3)}"
    output.mkdir(mode=0o700)
    print(f"Pilot results: {output}", flush=True)
    status = launch(output, api_key)
    (output / "exit_code").write_text(f"{status}\n")
    print(f"Pilot exit: {status}. Results: {output}", flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
