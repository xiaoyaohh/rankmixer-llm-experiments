"""Check the Git upload surface without creating or changing the project's .git.

Only files selected by Git after .gitignore are read. Findings contain relative
paths, line numbers and categories, never matching text or suspected values.
This common-pattern scan supports review; it is not a complete security proof.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


REPORT = "results/release_check.json"
MANIFEST = "RELEASE_FILES.txt"
MAX_BYTES = 5 * 1024 * 1024
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".csv", ".tsv"}
TEXT_NAMES = {".gitignore", ".gitattributes", ".env.example", "LICENSE"}
RAW_SUFFIXES = (".jsonl", ".pt", ".pth", ".npy", ".npz", ".tar.gz", ".tar", ".zip", ".parquet", ".log")
VARIANTS = ("baseline", "runner_best", "cli_best", "features_only", "recipe_only")
REQUIRED = (
    ".gitignore", ".gitattributes", ".env.example", "README.md",
    "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md",
    "third_party/AutoRSE/LICENSE", "third_party/AutoRSE/THIRD_PARTY_NOTICES.md",
    "docs/licensing.md", "docs/github-upload.md", ".github/workflows/checks.yml",
    "numeric_projection.py", "train.py", "run_trial.py", "random_search.py",
    "agent_search.py", "install_public_data.py", "requirements.txt",
    "research_agent/README.md", "research_agent/runner.py", "research_agent/worker.py",
    "research_agent/sandbox_exec.py", "research_agent/candidate_policy.py",
    "research_agent/cli_formal_autodl.py", "research_agent/cli_pilot.py",
    "research_agent/replicate_seed2025.py", "research_agent/frozen_config.json",
    "docs/reproduction.md", "docs/sources.md", "docs/evidence.md",
    "docs/rankmixer_trajectory.png", "analysis/plot_trajectory.py",
    "results/metrics.json", "results/provenance.json", "results/trajectory.json",
    "scripts/check_practice.py", "scripts/check_release.py", REPORT, MANIFEST,
) + tuple(f"research_agent/sources/{variant}/{name}" for variant in VARIANTS
          for name in ("numeric_projection.py", "recipe.py"))
IGNORE_PROBES = (
    "local_only/evidence.bin", "benchmark/data.bin", "experiments/result.json",
    "runs/result.json", ".env", ".env.private", "weights/checkpoint.bin",
    "cache/temporary.bin", "__pycache__/module.pyc", ".pytest_cache/state",
    ".venv/pyvenv.cfg", ".codex/auth.json", ".agents/state.json",
    "nested/auth.json", "nested/credentials.json", "private.pem", "id_ed25519",
    "raw/result.jsonl", "raw/model.pt", "raw/features.npy", "raw/evidence.tar.gz",
)
KEEP_PROBES = (
    "README.md", ".env.example", "scripts/check_release.py",
    "research_agent/sources/baseline/numeric_projection.py",
    "results/metrics.json", "docs/rankmixer_trajectory.png",
)


def git_environment():
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "PATHEXT", "LANG", "LC_ALL"}
    environment = {name: value for name, value in os.environ.items() if name.upper() in allowed}
    environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                       GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    return environment


def run_git(command, environment, *, data=None, accepted=(0,)):
    result = subprocess.run(command, input=data, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=environment, check=False)
    if result.returncode not in accepted:
        # Git diagnostics can include machine paths. Do not print or persist them.
        raise RuntimeError("Git could not complete the temporary-metadata check")
    return result.stdout


def git_candidates(project):
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git must be installed and available on PATH")
    environment = git_environment()
    with tempfile.TemporaryDirectory(prefix="rankmixer-release-") as temporary:
        metadata = Path(temporary) / "metadata.git"
        run_git([git, "-c", "init.templateDir=", "init", "--bare", "--quiet", str(metadata)], environment)
        command = [git, f"--git-dir={metadata}", f"--work-tree={project}", "-c", "core.quotePath=false"]
        files = run_git(command + ["ls-files", "--others", "--exclude-standard", "-z"], environment)
        candidates = sorted(part.decode("utf-8") for part in files.split(b"\0") if part)
        probes = IGNORE_PROBES + KEEP_PROBES
        ignored = run_git(command + ["check-ignore", "--no-index", "-z", "--stdin"], environment,
                          data=("\0".join(probes) + "\0").encode("utf-8"), accepted=(0, 1))
        ignored = {part.decode("utf-8") for part in ignored.split(b"\0") if part}
    return candidates, [
        {"path": path, "expected_ignored": expected, "ignored": path in ignored,
         "passed": (path in ignored) == expected}
        for expected, paths in ((True, IGNORE_PROBES), (False, KEEP_PROBES)) for path in paths
    ]


KEY_NAME = r"(?:DEEPSEEK_API_KEY|OPENAI_API_KEY|API[_-]?KEY|ACCESS[_-]?TOKEN|AUTH[_-]?TOKEN|CLIENT[_-]?SECRET|PASSWORD)"
QUOTED_ASSIGNMENT = re.compile(r"\b" + KEY_NAME + r"\b\s*[:=]\s*([\"'])([^\"'\r\n]*)\1", re.IGNORECASE)
BARE_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?" + KEY_NAME + r"\s*[:=]\s*([A-Za-z0-9_+./-]{8,})\s*(?:#.*)?$", re.IGNORECASE)
PATTERNS = (
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----")),
    ("credential_prefix", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16})\b")),
    ("url_credentials", re.compile(r"https?://[^/\s:@]+:[^@\s/]+@[^/\s]+")),
    ("bearer_value", re.compile(r"[\"']Bearer\s+[A-Za-z0-9._-]{16,}[\"']", re.IGNORECASE)),
    ("windows_absolute_path", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'<>|]+")),
    ("old_root_path", re.compile(r"(?<![\w])/" + "root" + r"(?:/|\b)")),
    ("ssh_endpoint", re.compile(r"\bconnect\.[A-Za-z0-9.-]+\.(?:seetacloud|autodl)\.com\b|\bssh://[^\s\"'<>]+|\broot@[A-Za-z0-9][A-Za-z0-9.-]+", re.IGNORECASE)),
)


def is_example(value):
    lowered = value.strip().lower()
    return (not lowered or lowered in {"none", "null", "true", "false", "...", "changeme"}
            or lowered.startswith(("$", "<", "your_", "your-", "replace_", "replace-", "example", "placeholder"))
            or re.fullmatch(r"x+", lowered) is not None)


def text_findings(path, content):
    username = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    personal_name = (re.compile(r"\b" + re.escape(username) + r"\b", re.IGNORECASE)
                     if len(username) >= 3 and username.lower() not in
                     {"root", "user", "runner", "admin", "administrator", "student", "default"} else None)
    for number, line in enumerate(content.splitlines(), 1):
        kinds = {kind for kind, expression in PATTERNS if expression.search(line)}
        if personal_name and personal_name.search(line):
            kinds.add("local_username")
        for expression in (QUOTED_ASSIGNMENT, BARE_ASSIGNMENT):
            match = expression.search(line)
            if match and not is_example(match.group(match.lastindex)):
                kinds.add("credential_assignment")
        for kind in sorted(kinds):
            yield {"path": path, "line": number, "kind": kind}


def protected_path(path):
    # Refuse to inspect local evidence or credential state even if a future
    # ignore-rule edit accidentally selects it for upload.
    parts = Path(path).parts
    name = parts[-1].lower()
    return (parts[0] in {"local_only", "benchmark", "runs", "experiments", "weights", "cache"}
            or any(part in {".codex", ".agents", ".aws", ".ssh", ".venv", "venv"} for part in parts)
            or (name.startswith(".env") and name != ".env.example")
            or name in {"auth.json", "credentials.json"}
            or name.startswith(("id_rsa", "id_ed25519"))
            or name.endswith((".pem", ".key")))


def check(project):
    (project / "results").mkdir(exist_ok=True)
    for relative in (REPORT, MANIFEST):
        target = project / relative
        if not target.exists():
            target.write_text("{}\n" if relative == REPORT else "", encoding="utf-8")
    candidates, ignore_checks = git_candidates(project)
    (project / MANIFEST).write_text("\n".join(candidates) + "\n", encoding="utf-8", newline="\n")
    findings = []
    selected = set(candidates)
    for path in REQUIRED:
        if path not in selected or not (project / path).is_file():
            findings.append({"path": path, "line": None, "kind": "required_file_missing_or_ignored"})
    for probe in ignore_checks:
        if not probe["passed"]:
            findings.append({"path": probe["path"], "line": None, "kind": "ignore_rule_mismatch"})
    text_count = 0
    for relative in candidates:
        if protected_path(relative):
            findings.append({"path": relative, "line": None, "kind": "protected_file_selected"})
            continue
        path = project / relative
        if path.is_symlink():
            findings.append({"path": relative, "line": None, "kind": "symlink_requires_review"})
            continue
        if path.stat().st_size > MAX_BYTES:
            findings.append({"path": relative, "line": None, "kind": "file_over_5_mib"})
            continue
        if relative.lower().endswith(RAW_SUFFIXES):
            findings.append({"path": relative, "line": None, "kind": "raw_artifact_selected"})
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_NAMES:
            text_count += 1
            try:
                content = path.read_text(encoding="utf-8-sig")
            except UnicodeError:
                findings.append({"path": relative, "line": None, "kind": "text_encoding_requires_review"})
                continue
            findings.extend(text_findings(relative, content))
    report = {
        "status": "passed" if not findings else "failed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "temporary Git metadata; ls-files --others --exclude-standard; no project .git mutation",
        "candidate_files": len(candidates), "text_files_scanned": text_count,
        "maximum_file_bytes": MAX_BYTES, "required_files": len(REQUIRED),
        "ignore_rule_checks": ignore_checks, "findings": findings,
        "limitations": "Common-pattern scan only. It is not a complete security proof. Ignored data, evidence, credentials and service state are not read.",
    }
    (project / REPORT).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{report['status'].upper()}: {len(candidates)} upload candidates; {len(findings)} findings")
    for finding in findings:
        number = f":{finding['line']}" if finding["line"] is not None else ""
        print(f"{finding['path']}{number}: {finding['kind']}")
    return 0 if not findings else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        return check(args.project_root.resolve(strict=True))
    except (OSError, RuntimeError, ValueError) as error:
        # Avoid exposing absolute paths or subprocess diagnostics from exceptions.
        print(f"FAILED: release check could not complete ({type(error).__name__})")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
