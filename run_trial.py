"""Run one RankMixer training experiment and return its JSON result."""

import json
from pathlib import Path
import subprocess
import sys
from time import time_ns


def run_trial(
    lr_dense: float,
    lr_embed: float,
    output_dir: str | Path,
    *,
    seed: int = 2024,
    mode: str = "smoke",
    data_root: str | Path | None = None,
    batch_size: int | None = None,
    smoke_steps: int | None = None,
    smoke_epochs: int | None = None,
    smoke_val_size: int | None = None,
) -> dict:
    """Run train.py with the current Python and read the completed result."""
    project_dir = Path(__file__).resolve().parent
    run_dir = (project_dir / output_dir).resolve()
    command = [
        sys.executable,
        "-u",
        str(project_dir / "train.py"),
        "--mode",
        mode,
        "--lr-dense",
        str(lr_dense),
        "--lr-embed",
        str(lr_embed),
        "--seed",
        str(seed),
        "--output-dir",
        str(run_dir),
    ]

    options = {
        "--data-root": data_root,
        "--batch-size": batch_size,
        "--smoke-steps": smoke_steps,
        "--smoke-epochs": smoke_epochs,
        "--smoke-val-size": smoke_val_size,
    }
    for flag, value in options.items():
        if value is not None:
            command.extend([flag, str(value)])
    subprocess.run(command, cwd=project_dir, check=True)

    with (run_dir / "result.json").open(encoding="utf-8") as result_file:
        return json.load(result_file)


if __name__ == "__main__":
    demo_dir = Path("runs") / f"runner_smoke_{time_ns()}"
    result = run_trial(0.0005, 0.005, demo_dir)
    print(f"Result file: {demo_dir / 'result.json'}")
    print(f"Best validation AUC: {result['best_val_auc']:.6f}")