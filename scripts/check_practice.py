"""Check the practice training interface on small synthetic CPU data.

Run from the project root: python scripts/check_practice.py
This validates execution and checkpoint loading, not recommendation quality.
Temporary data and the generated checkpoint are removed automatically.
"""

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=project / "results" / "local_practice_check.json")
    args = parser.parse_args()
    sys.path.insert(0, str(project))
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from run_trial import run_trial

    with tempfile.TemporaryDirectory(prefix="rankmixer-practice-check-") as temporary:
        workspace = Path(temporary)
        data_root = workspace / "input"
        rng = np.random.default_rng(17)
        for split in ("train", "val"):
            destination = data_root / split
            destination.mkdir(parents=True)
            np.save(destination / "numericals.npy", rng.normal(size=(8, 13)).astype("float32"))
            np.save(destination / "categoricals.npy", rng.integers(1, 3, size=(8, 26), dtype="int32"))
            np.save(destination / "labels.npy", np.array([0, 1] * 4, dtype="int8"))
        (data_root / "meta.json").write_text(json.dumps({"vocab_sizes": [2] * 26}), encoding="utf-8")
        result = run_trial(0.0005, 0.005, workspace / "trial", seed=2024,
                           data_root=data_root, batch_size=2, smoke_steps=1,
                           smoke_epochs=1, smoke_val_size=8)
        assert result["mode"] == "smoke" and result["seed"] == 2024
        assert result["lr_dense"] == 0.0005 and result["lr_embed"] == 0.005
        assert 0 <= result["best_val_auc"] <= 1

        import torch
        import sklearn
        from torch.utils.data import DataLoader
        from numeric_projection import RankMixer
        from train import CriteoDataset, evaluate

        torch.set_num_threads(2)
        checkpoint = torch.load(workspace / "trial" / "smoke_best.pt",
                                map_location="cpu", weights_only=True)
        model = RankMixer([2] * 26)
        model.load_state_dict(checkpoint["model.state_dict"])
        auc = evaluate(model, DataLoader(CriteoDataset(data_root, "val"), batch_size=8),
                       torch.device("cpu"))
        assert abs(auc - result["best_val_auc"]) < 1e-12

        report = {
            "status": "passed",
            "scope": "synthetic interface check; not a benchmark result",
            "checks": ["run_trial arguments", "one-step training", "result.json",
                       "checkpoint save and independent CPU reload", "sklearn AUC agreement"],
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                            "numpy": np.__version__, "sklearn": sklearn.__version__},
            "parameters": {"seed": 2024, "rows_per_split": 8, "vocab_sizes": [2] * 26,
                           "batch_size": 2, "epochs": 1, "training_steps": 1,
                           "lr_dense": 0.0005, "lr_embed": 0.005},
            "result": result,
            "independent_auc": auc,
            "temporary_files_removed": True,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Practice check passed. Report:", args.output.name)


if __name__ == "__main__":
    main()
