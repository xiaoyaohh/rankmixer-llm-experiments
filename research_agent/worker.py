"""Trusted RankMixer training and independent checkpoint evaluation."""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


SEED = 2024
EPOCHS = 3
BATCH_SIZE = 2048
VALIDATION_BATCH_SIZE = 32
SMOKE_STEPS = 4
SMOKE_VALIDATION_ROWS = 128


class CriteoDataset(Dataset):
    def __init__(self, root, split):
        data_dir = root / split
        self.numericals = np.load(data_dir / "numericals.npy", mmap_mode="r")
        self.categoricals = np.load(data_dir / "categoricals.npy", mmap_mode="r")
        self.labels = np.load(data_dir / "labels.npy", mmap_mode="r")
        size = len(self.numericals)
        if size == 0 or self.categoricals.shape[0] != size or self.labels.size != size:
            raise ValueError(f"Inconsistent or empty {split} arrays in {data_dir}")
        self.labels = self.labels.reshape(-1)

    def __len__(self):
        return len(self.numericals)

    def __getitem__(self, index):
        return (
            torch.tensor(self.numericals[index], dtype=torch.float32),
            torch.tensor(self.categoricals[index], dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.float32),
        )


def load_module(path, name):
    # Do not put the editable directory on sys.path where files could shadow
    # the evaluator's dependencies. Each worker process loads one candidate.
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None or not path.is_file():
        raise FileNotFoundError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def forward_logits(model, numerical, categorical):
    logits = model(numerical, categorical)
    expected_shape = (len(numerical), 1)
    if not isinstance(logits, torch.Tensor) or logits.shape != expected_shape:
        raise ValueError(f"RankMixer must return a tensor of shape {expected_shape}")
    return logits


def evaluate(model, loader, device, *, scores_path=None):
    """Compute the original scikit-learn ROC AUC over sigmoid scores."""
    model.eval()
    scores = []
    targets = []
    with torch.no_grad():
        for numerical, categorical, labels in loader:
            logits = forward_logits(model, numerical.to(device), categorical.to(device))
            scores.append(torch.sigmoid(logits.squeeze(-1)).cpu())
            targets.append(labels)
    probabilities = torch.cat(scores).numpy()
    auc = float(roc_auc_score(torch.cat(targets).numpy(), probabilities))
    if not math.isfinite(auc):
        raise ValueError("Validation AUC is not finite")
    if scores_path is not None:
        np.save(scores_path, probabilities, allow_pickle=False)
    return auc


def train(model, recipe, train_loader, val_loader, device, output, smoke):
    optimizers, schedulers = recipe.build_optimization(model)
    before_update = getattr(recipe, "before_update", None)
    best_auc = float("-inf")
    best_epoch = None
    history = []
    first_epoch_losses = []
    total_steps = 0
    checkpoint = None if smoke else output / "best.pt"
    for epoch in range(1, (1 if smoke else EPOCHS) + 1):
        model.train()
        for step, (numerical, categorical, labels) in enumerate(train_loader, start=1):
            for optimizer in optimizers:
                optimizer.zero_grad()
            logits = forward_logits(model, numerical.to(device), categorical.to(device))
            loss = recipe.training_loss(logits, labels.to(device).unsqueeze(-1))
            if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                raise ValueError("training_loss must return a scalar tensor")
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Nonfinite training loss: {loss_value}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if before_update is not None:
                before_update(optimizers, epoch, step)
            for optimizer in optimizers:
                optimizer.step()
            total_steps += 1
            if epoch == 1 and step <= 20:
                first_epoch_losses.append(loss_value)
            print(f"epoch={epoch} step={step} loss={loss_value:.6f}", flush=True)
            if smoke and step >= SMOKE_STEPS:
                break
        auc = evaluate(model, val_loader, device)
        print(f"epoch={epoch} val_auc={auc:.12f}", flush=True)
        history.append({"epoch": epoch, "val_auc": auc})
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            if checkpoint is not None:
                partial = checkpoint.with_suffix(".pt.part")
                torch.save({
                    "epoch": epoch,
                    "model.state_dict": model.state_dict(),
                    "val_auc": auc,
                }, partial)
                partial.replace(checkpoint)
        for scheduler in schedulers:
            scheduler.step()
    return {
        "best_val_auc": best_auc,
        "best_epoch": best_epoch,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "epoch_val_auc": history,
        "first_epoch_losses": first_epoch_losses,
        "steps": total_steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full", "evaluate"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    scoring = args.mode == "evaluate"
    smoke = args.mode == "smoke"
    if scoring != (args.checkpoint is not None):
        parser.error("--checkpoint is required only in evaluate mode")
    if args.mode == "full" and not torch.cuda.is_available():
        parser.error("full mode requires CUDA")

    started = perf_counter()
    candidate = args.candidate.resolve()
    data_root = args.data_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys.dont_write_bytecode = True
    model_module = load_module(candidate / "numeric_projection.py", "_rankmixer_candidate")
    if not scoring:
        recipe = load_module(candidate / "recipe.py", "_rankmixer_recipe")
        dataset = CriteoDataset(data_root, "train")
        batch_size = 32 if smoke and device.type == "cpu" else BATCH_SIZE
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    with (data_root / "meta.json").open(encoding="utf-8") as metadata:
        vocab_sizes = json.load(metadata)["vocab_sizes"]
    torch.manual_seed(args.seed)
    model = model_module.RankMixer(vocab_sizes).to(device)
    val_data = CriteoDataset(data_root, "val")
    if smoke:
        val_data = Subset(val_data, range(min(len(val_data), SMOKE_VALIDATION_ROWS)))
    val_loader = DataLoader(val_data, batch_size=VALIDATION_BATCH_SIZE, shuffle=False, num_workers=0)

    if scoring:
        path = args.checkpoint.resolve()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model.state_dict"], strict=True)
        auc = evaluate(model, val_loader, device, scores_path=output / "predictions.npy")
        result = {"best_val_auc": auc, "best_epoch": checkpoint["epoch"], "checkpoint": str(path)}
        print(f"verified_val_auc={auc:.12f}", flush=True)
    else:
        result = train(model, recipe, train_loader, val_loader, device, output, smoke)
        result["train_batch_size"] = batch_size

    result.update(
        mode=args.mode,
        seed=args.seed,
        device=str(device),
        val_rows=len(val_data),
        elapsed_seconds=perf_counter() - started,
    )
    partial = output / "result.json.part"
    partial.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(output / "result.json")


if __name__ == "__main__":
    main()
