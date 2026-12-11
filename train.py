import torch
import json
import argparse
import numpy as np
from numeric_projection import RankMixer
from torch import nn
from torch.utils.data import Dataset, DataLoader,Subset
from pathlib import Path
from sklearn.metrics import roc_auc_score
from time import perf_counter, time_ns

def build_optimizers(model,lr_dense,lr_embed):
    embed_params = list(model.tokenizer.embedding_tables.parameters())
    embed_ids = {id(p) for p in embed_params}
    dense_params = [p for p in model.parameters() if id(p) not in embed_ids]

    adagrad_optimizer = torch.optim.Adagrad(
        embed_params,
        lr = lr_embed,
        eps = 1e-8
    )

    RMS_optimizer = torch.optim.RMSprop(
        dense_params,
        lr = lr_dense,
        alpha = 0.99,
        eps = 1e-8
    )

    assert (len(embed_params))==26
    dense_ids = {id(p) for p in dense_params}
    all_ids = {id(p) for p in model.parameters()}
    assert (embed_ids | dense_ids) == all_ids
    print(embed_ids.isdisjoint(dense_ids))
    return adagrad_optimizer, RMS_optimizer

class CriteoDataset(Dataset):
    def __init__(self,root_dir,split):
        super().__init__()
        self.data_dir = Path(root_dir) / split
        self.numericals = np.load(self.data_dir / "numericals.npy", mmap_mode="r")
        self.categoricals = np.load(self.data_dir / "categoricals.npy", mmap_mode="r")
        self.labels_all = np.load(self.data_dir / "labels.npy", mmap_mode="r")

    def __len__(self):
        return len(self.numericals)

    def __getitem__(self,ids):
        x_num = torch.tensor(self.numericals[ids],dtype=torch.float32)
        x_cat = torch.tensor(self.categoricals[ids],dtype=torch.long)
        labels = torch.tensor(self.labels_all[ids],dtype=torch.float32)
        return x_num, x_cat,labels

def evaluate(model,val_loader,device):
    model.eval()
    all_scores = []
    all_labels = []
    with torch.no_grad():
        for x_num,x_cat,labels in val_loader:
            x_num = x_num.to(device)
            x_cat = x_cat.to(device)
            logits = model(x_num,x_cat).squeeze(-1)
            all_scores.append(torch.sigmoid(logits).cpu())
            all_labels.append(labels.cpu())
        final_scores = torch.cat(all_scores).numpy()
        final_labels = torch.cat(all_labels).numpy()
        return roc_auc_score(final_labels, final_scores)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices = ["smoke","baseline"],
        default= "smoke"
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr-dense", type=float, default=0.001)
    parser.add_argument("--lr-embed", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-root", type=Path,
                        help="Criteo input directory containing meta.json and train/val")
    parser.add_argument("--smoke-steps", type=int, default=4)
    parser.add_argument("--smoke-epochs", type=int, default=2)
    parser.add_argument("--smoke-val-size", type=int, default=128)
    args = parser.parse_args()
    if any(value <= 0 for value in (args.smoke_steps, args.smoke_epochs, args.smoke_val_size)):
        parser.error("smoke limits must be positive")
    if args.lr_dense <= 0 or args.lr_embed <= 0:
        parser.error("learning rates must be positive")

    is_smoke = args.mode == "smoke"
    num_epochs = args.smoke_epochs if is_smoke else 3
    batch_size = 32 if is_smoke else 2048
    if is_smoke and args.batch_size is not None:
        if args.batch_size <= 0:
            parser.error("--batch-size 必须大于 0")
        batch_size = args.batch_size
    max_train_steps = args.smoke_steps if is_smoke else None
    val_size = args.smoke_val_size if is_smoke else None
    weight_filename = "smoke_best.pt" if is_smoke else "baseline_best.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "baseline" and device.type != "cuda":
        parser.error("正式训练需要 CUDA，请先用 --mode smoke。")
    print(f"模式：{args.mode}，训练设备：{device}")

    project_dir = Path(__file__).resolve().parent
    run_dir = args.output_dir or project_dir / "runs" / f"{args.mode}_{time_ns()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    root_dir = (
        project_dir / "benchmark" / "tasks" / "rankmixer_task" 
        / "environment" / "datasets" / "criteo5m" / "input"
        )
    root_dir = args.data_root or root_dir
    train_dataset = CriteoDataset(root_dir, split="train")
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )
    with (root_dir / "meta.json").open(encoding="utf-8") as f:
        vocab_sizes = json.load(f)["vocab_sizes"]

    torch.manual_seed(args.seed)
    model = RankMixer(vocab_sizes).to(device)
    adagrad_optimizer, RMS_optimizer = build_optimizers(model, lr_dense=args.lr_dense, lr_embed=args.lr_embed)
    BCE_loss = nn.BCEWithLogitsLoss()

    embed_scheduler = torch.optim.lr_scheduler.StepLR(
        adagrad_optimizer, step_size=1, gamma=0.5
    )
    dense_scheduler = torch.optim.lr_scheduler.StepLR(
        RMS_optimizer,step_size=1,gamma=0.5
    )

    val_dataset = CriteoDataset(root_dir, split="val")
    val_data = val_dataset if val_size is None else Subset(val_dataset, range(min(val_size, len(val_dataset))))
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False, num_workers=0)
    best_auc = float("-inf")
    for epoch in range(1, num_epochs + 1):
        model.train()
        print(f"Adagrad 学习率: {adagrad_optimizer.param_groups[0]['lr']}")
        print(f"RMSprop 学习率: {RMS_optimizer.param_groups[0]['lr']}")
        for step,(x_num,x_cat,labels) in enumerate(train_loader,start=1):
            adagrad_optimizer.zero_grad()
            RMS_optimizer.zero_grad()

            x_num = x_num.to(device)
            x_cat = x_cat.to(device)
            labels = labels.to(device)
            logits = model(x_num,x_cat)

            loss = BCE_loss(logits,labels.unsqueeze(-1))
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"训练损失异常：{loss.item()}")
            loss.backward()

            grad_norm = nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)

            adagrad_optimizer.step()
            RMS_optimizer.step()

            print(f"step={step}, logits={tuple(logits.shape)}, loss={loss.item():.6f}")

            if max_train_steps is not None and step >= max_train_steps:
                break

        val_auc = evaluate(model,val_loader,device)
        print(f"验证 AUC: {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            checkpoint = {
                "epoch": epoch,
                "model.state_dict": model.state_dict(),
                "val_auc": val_auc,
            }
            torch.save(checkpoint, run_dir / weight_filename)
            print(f"已保存最佳权重：epoch={epoch}, AUC={val_auc:.4f}")

        embed_scheduler.step()
        dense_scheduler.step()
    result = {
        "mode": args.mode,
        "seed": args.seed,
        "lr_dense": args.lr_dense,
        "lr_embed": args.lr_embed,
        "best_epoch": best_epoch,
        "best_val_auc": best_auc,
        "elapsed_seconds": perf_counter() - started,
    }
    (run_dir / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
