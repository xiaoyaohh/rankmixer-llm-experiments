"""Request a fixed GPU job from the workspace's external evaluator."""

import json
from pathlib import Path
import secrets
import sys
import time


def main(arguments):
    work = Path.cwd()
    feedback = work.parent / "feedback"
    if len(arguments) == 1 and arguments[0] in ("smoke", "full"):
        job = secrets.token_hex(12)
        (work / ".gpu_jobs" / f"{job}.{arguments[0]}").touch(exist_ok=False)
        print(json.dumps({"job_id": job, "status": "queued"}))
    elif arguments == ["status"]:
        print((feedback / "status.json").read_text(encoding="utf-8"))
    elif len(arguments) == 2 and arguments[0] in ("status", "wait"):
        job = arguments[1]
        if len(job) != 24 or any(c not in "0123456789abcdef" for c in job):
            raise SystemExit("Invalid job id")
        deadline = time.monotonic() + (40 if arguments[0] == "wait" else 0)
        record = feedback / f"{job}.json"
        while True:
            result = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {"status": "queued"}
            if result["status"] not in ("queued", "smoke", "training", "evaluating") or time.monotonic() >= deadline:
                print(json.dumps(result, ensure_ascii=False, indent=2))
                break
            time.sleep(1)
    else:
        raise SystemExit("Use smoke, full, status [job_id], or wait job_id")


if __name__ == "__main__":
    main(sys.argv[1:])
