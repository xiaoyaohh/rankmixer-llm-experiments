# 复现协议

## 环境和数据

历史 GPU：AutoDL RTX4090；Python3.12 / PyTorch2.8.0+cu128 / scikit-learn1.9.1。历史 NumPy 的精确版本没有从已有包确认，不能把当前本地版本当作历史锁文件。根目录 `requirements.txt` 用于功能检查；要比较历史分数，请尽量使用历史 GPU 软件环境，并记录新环境版本。

GPU 环境可按以下顺序安装，再确认 `torch.cuda.is_available()`；已有 AutoDL 环境先检查版本，避免重复安装：

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'numpy>=1.26,<3' scikit-learn==1.9.1
python -c 'import sys,torch,numpy,sklearn; print(sys.version,torch.__version__,numpy.__version__,sklearn.__version__); assert torch.cuda.is_available()'
```

原始公开数据包来自安装器中固定的 `Ray0311/AutoRSE` 数据集发布，ZIP SHA256 为 `4185fa03339cd37df9591906ef1e2e309beec6b3676e724d2c60916b13679414`。安装器默认远端 revision 为 main，但会严格核对固定 ZIP 字节，发布变化会失败而不会悄悄换数据；可传归档对应 commit revision。此次整理未重新联网下载。

期望数据根目录为 `benchmark/tasks/rankmixer_task/environment/datasets/criteo5m/input/`，包含 `meta.json`、`train/{numericals,categoricals,labels}.npy`、`val/` 同名数组。数值列13、类别列26，训练400万行、验证50万行。原有 `test/` 数据保留，但正式成绩没有用它，不能称为测试 AUC。

## 早期练习

根目录的 `numeric_projection.py` 与冻结原版一致。`train.py` 从恢复 overlay 中恢复了后续参数版本，使 `run_trial.py`、随机搜索和早期 DeepSeek 选参的接口重新一致。默认 seed2024、dense RMSprop LR .001、embedding Adagrad LR .01、epoch StepLR gamma .5 均保留。正式基线三轮、batch2048，验证batch32。每轮选择最佳公开验证 AUC，并写 `result.json` 与检查点。

```bash
python train.py --mode baseline --seed 2024 --lr-dense .001 --lr-embed .01 --output-dir runs/baseline_seed2024
python random_search.py --mode baseline --trials 3 --seed 2024 --search-seed 2024
```

`--data-root` 和 `--smoke-*` 是整理时添加的可选本地检查参数；不传时保持原默认。正式基线不使用 smoke 覆盖参数。每个新实验用新输出目录，不把本次结果覆盖到历史材料。

## 两套研究 Agent

两套系统各只搜索一次，训练 seed2024，六小时墙钟预算包含模型调用、排错、短测、训练和评分。候选只可改模型与 `recipe.py`；worker、数据划分、AUC 和验收条件固定。短测四个 CUDA 批次、128 条验证，只用于诊断。正式候选训练三轮，并从保存权重独立复评50万条验证，复评分数才用于保留或回退。详见 [执行入口](../research_agent/README.md)。

本地没有正式基线权重。`research_agent/rebuild_baseline.sh` 是未来获得 GPU 后的重建入口，会使用固定原版；执行前请自行确认 GPU 环境和预算。它不由任何本地检查自动触发。重建环境可能产生不同分数，应记录本次原版 AUC；预检使用该次 `result.json` 做一致性校验。

## seed2025 五组冻结复跑

`research_agent/sources/` 的十个文件与 protocol 包及实际执行结果包逐字节一致。运行器会比较 `frozen_config.json` 的组合源码哈希，并按 baseline、runner_best、cli_best、features_only、recipe_only 顺序执行。五组都使用 seed2025、batch2048、三轮、5862个训练step，最佳轮次权重独立重载复评。新执行的输出必须放新目录：

```bash
python research_agent/replicate_seed2025.py --output-dir experiments/seed2025_new_run
```

此命令需要先完成 Linux worker runtime 准备和 GPU 空闲检查；不是本地静态验证命令。冻结配方的复跑没有再次搜索，也不要求调用 DeepSeek。两因素消融由人工构造，`recipe_only` 的0.794298974属于这一实验。

## 轨迹图

```bash
python -m pip install -r requirements-analysis.txt
python analysis/plot_trajectory.py
```

绘图读取可公开的 `results/trajectory.json`，输出 `docs/rankmixer_trajectory.png`。该 JSON 从原始归档的完整复评事件计算，包含所有已完成复评的时间点与提升阶梯；原始日志仅本地保留。中文字体优先使用 Microsoft YaHei / Noto Sans CJK SC；无合适字体时可设置 `RANKMIXER_FONT` 为字体文件路径。仓库已有历史生成的图。
