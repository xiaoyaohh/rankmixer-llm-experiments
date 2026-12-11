"""Check frozen evidence, data headers and optionally synthetic model gradients.

No network/API calls, real-data training or existing checkpoint loading occur.
Run: python scripts/check_project.py --models
"""
import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "research_agent"
sys.dont_write_bytecode = True
sys.path.insert(0, str(AGENT))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="CPU synthetic forward/backward for all five variants")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/local_project_check.json")
    args = parser.parse_args()
    excluded = {"local_only", "benchmark", "runs", "experiments", "__pycache__", ".git", ".venv"}
    files = [p for p in ROOT.rglob("*.py") if not excluded.intersection(p.relative_to(ROOT).parts)]
    for path in files:
        compile(path.read_text(encoding="utf-8"), str(path.relative_to(ROOT)), "exec")

    from runner import read_sources, source_digest
    from candidate_policy import validate_candidate_sources
    config = json.loads((AGENT / "frozen_config.json").read_text(encoding="utf-8"))
    provenance = json.loads((ROOT / "results/provenance.json").read_text(encoding="utf-8"))
    variants = []
    for name, entry in config["variants"].items():
        source = AGENT / "sources" / name
        assert source_digest(read_sources(source)) == entry["source_sha256"], name
        for filename, evidence in provenance["sources"][name]["files"].items():
            assert digest(source / filename) == evidence["sha256"], (name, filename)
        validate_candidate_sources(source)
        variants.append({"variant": name, "source_digest": "passed", "candidate_policy": "passed"})
    assert digest(ROOT / "numeric_projection.py") == digest(AGENT / "sources/baseline/numeric_projection.py")
    assert digest(AGENT / "default_recipe.py") == digest(AGENT / "sources/baseline/recipe.py")

    archives = []
    for name, entry in provenance["archives"].items():
        path = ROOT / entry["local_location"]
        if path.is_file():
            assert digest(path) == entry["sha256"], name
            archives.append({"archive": name, "sha256": "passed"})
        else:
            archives.append({"archive": name, "status": "not included in this checkout"})

    report = {"status": "passed", "scope": "local functionality; no historical GPU AUC reproduction",
              "environment": {"python": platform.python_version()}, "compiled_python_files": len(files),
              "frozen_variants": variants, "local_archives": archives,
              "model_checks": "not requested", "data_headers": "not present"}

    data = args.data_root or ROOT / "benchmark/tasks/rankmixer_task/environment/datasets/criteo5m/input"
    if (data / "meta.json").is_file():
        import numpy as np
        meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
        assert len(meta["vocab_sizes"]) == 26
        headers = {}
        for split, rows in (("train", 4_000_000), ("val", 500_000)):
            shapes = {}
            for filename, shape in (("numericals", (rows, 13)), ("categoricals", (rows, 26)), ("labels", (rows,))):
                array = np.load(data / split / f"{filename}.npy", mmap_mode="r", allow_pickle=False)
                assert array.shape == shape, (split, filename, array.shape)
                shapes[filename] = {"shape": list(array.shape), "dtype": str(array.dtype)}
                del array
            headers[split] = shapes
        report["data_headers"] = headers

    if args.models:
        import numpy as np
        import sklearn
        import torch
        from worker import load_module, forward_logits
        torch.set_num_threads(2)
        report["environment"].update(torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__)
        checks = []
        for name in config["variants"]:
            torch.manual_seed(2024)
            directory = AGENT / "sources" / name
            model_module = load_module(directory / "numeric_projection.py", f"check_model_{name}")
            recipe = load_module(directory / "recipe.py", f"check_recipe_{name}")
            model = model_module.RankMixer([2] * 26).cpu().train()
            x_num, x_cat = torch.randn(2, 13), torch.ones(2, 26, dtype=torch.long)
            logits = forward_logits(model, x_num, x_cat)
            loss = recipe.training_loss(logits, torch.tensor([[0.0], [1.0]]))
            assert loss.ndim == 0 and torch.isfinite(loss).item()
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.requires_grad]
            assert gradients and all(g is not None and torch.isfinite(g).all().item() for g in gradients)
            optimizers, schedulers = recipe.build_optimization(model)
            groups = [p for optimizer in optimizers for group in optimizer.param_groups for p in group["params"]]
            assert len(groups) == len({id(p) for p in groups}) == len(list(model.parameters()))
            assert {id(p) for p in groups} == {id(p) for p in model.parameters()}
            checks.append({"variant": name, "logits_shape": list(logits.shape), "finite_loss": True,
                           "finite_gradients": True, "optimizer_parameter_partition": "passed"})
            print(f"{name}: forward/backward and optimizer groups passed", flush=True)
            del model, logits, loss, gradients, optimizers, schedulers, groups
            gc.collect()
        report["model_checks"] = checks

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Project check passed: {len(files)} Python files, {len(variants)} frozen variants.")


if __name__ == "__main__":
    main()
