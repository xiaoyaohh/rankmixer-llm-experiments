#!/usr/bin/env python3
"""Run one frozen worker on AutoDL with a dedicated UID and restricted syscalls."""

import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import pwd
import resource
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile


RUNTIME = Path("/var/lib/rankmixer-research-runtime")
WORKER_ID = 61037
DATA_FILES = ("meta.json",) + tuple(
    f"{split}/{name}.npy"
    for split in ("train", "val")
    for name in ("numericals", "categoricals", "labels")
)


def require_linux_root():
    if sys.platform != "linux" or os.geteuid() != 0:
        raise RuntimeError("This wrapper requires the root account inside the AutoDL Linux container")
    try:
        pwd.getpwuid(WORKER_ID)
    except KeyError:
        return
    raise RuntimeError(f"Dedicated worker UID {WORKER_ID} is already in use")


def prepare(argv):
    parser = argparse.ArgumentParser(description="Prepare a read-only runtime for the GPU worker")
    parser.add_argument("--source-python", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    python = args.source_python.resolve(strict=True)
    data_root = args.data_root.resolve(strict=True)
    prefix = python.parent.parent
    manifest = {"source_python": str(python), "source_data": str(data_root), "python_name": python.name}
    if RUNTIME.exists():
        if json.loads((RUNTIME / "manifest.json").read_text()) != manifest:
            raise RuntimeError(f"{RUNTIME} was prepared with a different interpreter or dataset")
        print(f"Existing worker runtime: {RUNTIME}")
        return

    with tempfile.TemporaryDirectory(prefix=".rankmixer-prepare-", dir=RUNTIME.parent) as temporary:
        staged = Path(temporary) / "runtime"
        staged.mkdir(mode=0o755)
        interpreter = staged / "python"
        interpreter.mkdir(mode=0o755)
        binaries = interpreter / "bin"
        binaries.mkdir(mode=0o755)
        shutil.copy2(python, binaries / python.name)
        shutil.copytree(prefix / "lib", interpreter / "lib", symlinks=True)
        for entry in interpreter.rglob("*"):
            if not entry.is_symlink():
                entry.chmod(stat.S_IMODE(entry.stat().st_mode) & ~0o022)
        data = staged / "data"
        for name in DATA_FILES:
            destination = data / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(data_root / name, destination)
            destination.chmod(0o444)
        (staged / "trials").mkdir(mode=0o711)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staged.rename(RUNTIME)
    print(f"Prepared worker runtime: {RUNTIME}")


class ArgumentComparison(ctypes.Structure):
    _fields_ = [("argument", ctypes.c_uint), ("operator", ctypes.c_int),
                ("value_a", ctypes.c_uint64), ("value_b", ctypes.c_uint64)]


def restrict_syscalls():
    """Keep local threads and CUDA access while preventing Internet sockets and job detachment."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "could not restrict privilege gain")
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                             ctypes.c_int, ctypes.c_uint,
                                             ctypes.POINTER(ArgumentComparison)]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("Could not create the worker syscall filter")

    def deny(name, error=errno.EPERM, comparison=None):
        number = seccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
        result = seccomp.seccomp_rule_add_array(
            context, 0x00050000 | error, number,
            int(comparison is not None), ctypes.byref(comparison) if comparison else None,
        )
        if result != 0:
            raise OSError(-result, f"could not restrict {name}")

    try:
        deny("socket", comparison=ArgumentComparison(0, 1, socket.AF_UNIX, 0))  # SCMP_CMP_NE
        deny("clone", comparison=ArgumentComparison(0, 7, 0x10000, 0))  # SCMP_CMP_MASKED_EQ, CLONE_THREAD
        deny("clone3", errno.ENOSYS)  # glibc can fall back to clone for ordinary threads
        for name in ("fork", "vfork", "setsid", "setpgid", "ptrace", "process_vm_readv", "process_vm_writev", "unshare"):
            deny(name)
        result = seccomp.seccomp_load(context)
        if result != 0:
            raise OSError(-result, "could not install the worker syscall filter")
    finally:
        seccomp.seccomp_release(context)


def copy_output(source, destination, limit):
    with os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as incoming:
        info = os.fstat(incoming.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError(f"Unexpected worker output: {source.name}")
        with destination.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)


def interrupted(signum, _frame):
    raise SystemExit(128 + signum)


def execute(argv):
    if len(argv) < 3 or argv[1] != "-u" or Path(argv[2]).name != "worker.py":
        raise ValueError("Expected the frozen worker command: python -u worker.py ...")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full", "evaluate"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv[3:])
    manifest = json.loads((RUNTIME / "manifest.json").read_text())
    if args.data_root.resolve() != Path(manifest["source_data"]):
        raise ValueError("Dataset differs from the prepared fixed worker dataset")
    if args.output.exists():
        raise FileExistsError(args.output)
    interpreter = RUNTIME / "python"
    python = interpreter / "bin" / manifest["python_name"]

    with tempfile.TemporaryDirectory(prefix="worker-", dir=RUNTIME / "trials") as temporary:
        sandbox = Path(temporary)
        sandbox.chmod(0o711)
        source = sandbox / "source"
        source.mkdir(mode=0o755)
        for name, path in (("worker.py", Path(argv[2])), ("numeric_projection.py", args.candidate / "numeric_projection.py"),
                           ("recipe.py", args.candidate / "recipe.py")):
            destination = source / name
            shutil.copyfile(path, destination)
            destination.chmod(0o444)
        scratch = sandbox / "scratch"
        scratch.mkdir(mode=0o700)
        os.chown(scratch, WORKER_ID, WORKER_ID)
        result = scratch / "output"
        command = [str(python), "-u", str(source / "worker.py"), "--candidate", str(source),
                   "--data-root", str(RUNTIME / "data"), "--output", str(result), "--mode", args.mode]
        if args.seed is not None:
            command.extend(("--seed", str(args.seed)))
        if args.checkpoint is not None:
            checkpoint = source / "checkpoint.pt"
            shutil.copyfile(args.checkpoint, checkpoint)
            checkpoint.chmod(0o444)
            command.extend(("--checkpoint", str(checkpoint)))
        environment = {
            "HOME": str(scratch), "TMPDIR": str(scratch), "PATH": f"{interpreter / 'bin'}:/usr/bin:/bin",
            "LD_LIBRARY_PATH": f"{interpreter / 'lib'}:/usr/local/cuda/lib64",
            "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8",
            "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
        }
        process = subprocess.run(command, cwd=scratch, env=environment, stdin=subprocess.DEVNULL,
                                 user=WORKER_ID, group=WORKER_ID, extra_groups=[],
                                 preexec_fn=restrict_syscalls, umask=0o077, check=False)
        if process.returncode:
            return process.returncode
        if not stat.S_ISDIR(result.lstat().st_mode):
            raise ValueError("Worker output must be a real directory")
        with tempfile.TemporaryDirectory(prefix=".validated-", dir=args.output.parent) as temporary_output:
            staged = Path(temporary_output) / "output"
            staged.mkdir(mode=0o700)
            copy_output(result / "result.json", staged / "result.json", 1_000_000)
            report = json.loads((staged / "result.json").read_text())
            if args.mode == "full":
                copy_output(result / "best.pt", staged / "best.pt", 4 * 1024**3)
                report["checkpoint"] = str(args.output / "best.pt")
            elif args.checkpoint is not None:
                copy_output(result / "predictions.npy", staged / "predictions.npy", 16 * 1024**2)
                report["checkpoint"] = str(args.checkpoint)
            (staged / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            staged.rename(args.output)
    return 0


if __name__ == "__main__":
    require_linux_root()
    os.umask(0o022)
    signal.signal(signal.SIGTERM, interrupted)
    if sys.argv[1:2] == ["--prepare"]:
        prepare(sys.argv[2:])
    else:
        raise SystemExit(execute(sys.argv[1:]))
