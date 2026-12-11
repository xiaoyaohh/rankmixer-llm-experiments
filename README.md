# RankMixer：LLM 驱动的推荐模型实验优化

[![Source checks](https://github.com/xiaoyaohh/rankmixer-llm-experiments/actions/workflows/checks.yml/badge.svg)](https://github.com/xiaoyaohh/rankmixer-llm-experiments/actions/workflows/checks.yml)

本项目围绕固定的 RankMixer 点击率预测任务，比较两种 LLM 驱动的实验方式：DeepSeek 提案加固定流程 runner，以及 DeepSeek 通过 Codex CLI 自主使用代码和终端工具。两套系统各有六小时搜索预算，后续使用冻结配置复跑和人工设计的消融检验结果。模型、训练与独立复评均复用现有实现。本项目使用 Criteo-5M **公开验证集 AUC**，不是 AutoRSE 官方隐藏测试成绩。

## 项目能力范围

- **runner：LLM 指导的自动化实验工作流。** DeepSeek 根据源码和近期结果提出假设及补丁，控制器按固定顺序执行短测、完整训练、独立复评和保留或回退。
- **CLI：限定任务内的模型代码优化 Agent。** DeepSeek 通过 Codex CLI 读取源码、修改代码、查看日志和提交实验；独立 GPU worker 固定训练与评分协议。
- 项目属于单任务 AutoML 方向的工程实践。当前没有实现自主检索或阅读论文、自动确定研究课题、系统规划对照与消融、跨项目研究知识库。
- seed2025 跨种子复跑及特征/配方消融由人工设计并通过脚本执行，不是 Agent 自主规划的成果。开发使用了 AI 辅助，不声称所有代码均为独立手写。

## 项目里的几条路线

| 路线 | 入口 | 能做什么 |
|---|---|---|
| RankMixer 实现与训练 | `numeric_projection.py`、`train.py` | 数值投影、类别嵌入、两层 token mixing、训练与验证 |
| 早期调参练习 | `run_trial.py`、`random_search.py`、`agent_search.py` | 相同学习率网格上的随机搜索 / DeepSeek 选参；不是后来的六小时代码搜索 |
| LLM 固定流程工作流 | `research_agent/runner.py` | DeepSeek 提议源码补丁；控制器按固定顺序做校验、短测、训练、独立复评、保留或回退 |
| 受约束 CLI 代码优化 Agent | `research_agent/cli_formal_autodl.py` | Codex CLI 0.147.0 驱动 DeepSeek，用终端和编辑工具自主迭代；外部 GPU worker 独立执行和验收 |
| 冻结配置复跑与消融 | `research_agent/replicate_seed2025.py` | 五组源码与配方冻结，换 seed2025 训练并独立复评 |

## 已完成的结果

同一 Criteo-5M 划分：400 万训练、50 万公开验证；每组 batch2048、三轮训练，独立重载最佳轮次权重，用 sklearn 重新计算 AUC。

| 方案 | seed2024 搜索 / 基线 AUC | seed2025 冻结复跑 / 消融 AUC |
|---|---:|---:|
| 原版 | 0.788228021 | 0.787875701 |
| runner 最佳 `trial_032` | 0.793732562 | 0.792259581 |
| CLI 最佳 `ee05a104d70d011ae6d06819` | 0.793952555 | 0.793557072 |
| 只改特征处理 | — | 0.788211269 |
| 只改训练配方 | — | 0.794298974 |

两套实验系统各搜索一次，各有六小时墙钟预算，分别完成 32 / 26 个完整复评候选；首次超过原版约为 90 / 24 分钟。`recipe_only` 是人工从 CLI 获胜方案构造的 seed2025 消融，不能记作 Agent 原搜索成绩。特征组包含原数值与带符号 log1p、数值与类别 BatchNorm；配方组包含 embedding Adagrad LR .02、dense AdamW LR .0005、weight_decay .01。

两个种子的结果支持这两个冻结方案在本划分上的收益；公开验证集反复用于选择、单次搜索和单种子消融限制了结论。这里不宣称统计显著、隐藏测试泛化，或单独证明 CLI 框架造成了更好的成绩。[精确数值](results/metrics.json) · [搜索轨迹](docs/trajectory_analysis.md) · [复跑与消融](docs/replication_ablation.md)

## 目录

- 根目录 Python 文件：模型、训练、数据安装与早期搜索入口。
- `research_agent/`：两套 Agent、独立 worker、执行隔离与部署脚本。
- `research_agent/sources/`：五组实验的原样冻结模型与配方；`frozen_config.json` 保存组合源码哈希。
- `results/`：可公开的指标、轨迹数据、来源哈希和本地检查记录。
- `docs/`、`analysis/`：说明、原轨迹图和可重新绘图的入口。
- `scripts/`：无需 API 的本地检查。
- `benchmark/`：本地数据；`local_only/`：原始归档、历史源码和短跑权重。二者均被 Git 排除。
- `runs/`、`experiments/`：新运行的输出，也被 Git 排除。

## 先在本地检查

建议单独环境；已有环境无需重复创建。依赖安装会联网，下面的检查本身不联网、不调用 API。

```bash
python -m pip install -r requirements.txt
python scripts/check_project.py --models
python scripts/check_practice.py
python scripts/check_release.py
```

第一项检查五组冻结哈希、候选约束、数据头（如有本地数据）及合成输入的前向/反向传播；第二项用临时小数据走完 `run_trial → train → 保存 → 重载复评`，结束后清理临时数据和权重。合成数据 AUC 只用于检查链路，不能与上表比较。

GitHub Actions 会在推送和拉取请求时自动检查源码语法、冻结源码哈希、候选约束与发布文件范围。这些轻量检查仅使用 Python 标准库，不安装训练依赖、不调用 API、不下载数据，也不代表重新运行历史 GPU 实验。合成 CPU 训练检查按上面的命令在本地运行。

## 数据与训练

已有本地数据可以直接复用。干净下载时只安装本任务：

```bash
python install_public_data.py --task rankmixer --root .
# 或：python install_public_data.py --archive /path/to/recagent-data-public-v2.zip --task rankmixer --root .
python train.py --mode smoke --output-dir runs/smoke
python random_search.py --mode smoke --trials 2
```

安装器核验固定 ZIP 的尺寸、SHA256 和成员清单，不会执行数据文件。正式训练 `--mode baseline` 需要 CUDA。早期 Agent 选参还需在终端设置 `DEEPSEEK_API_KEY`，例如 `python agent_search.py --mode baseline --trials 3 --policy coordinate --baseline-auc <本次基线AUC>`。`smoke` 默认两轮、每轮四批、128 条验证；它与研究 worker 的四批单轮短测协议不同。

## 正式实验复现

历史环境是 AutoDL RTX4090、Python3.12、PyTorch2.8.0+cu128、sklearn1.9.1。Agent 执行隔离依赖 Linux root、CUDA、libseccomp；Windows 本地验证覆盖模型和练习链路。[部署与命令](research_agent/README.md) · [复现协议与环境](docs/reproduction.md)

本地保留的 `smoke_best.pt` 是早期短跑权重，历史 AUC 约 0.49479，不能作为正式基线。正式权重上次仅在云端保存，本项目不假设其仍可取回。搜索复现前必须准备或重新训练正式原版权重，再做独立复评。此次整理没有连接云端或启动 GPU 训练。

[证据来源与版本选择](docs/evidence.md) · [整理与本地保留说明](docs/cleanup.md) · [依赖与来源说明](docs/sources.md)

## 面试展示

[5 页面试介绍](docs/interview/RankMixer项目面试介绍.pptx)，逐页讲稿位于 PowerPoint 演讲者备注中。

## 许可与来源

本项目代码采用 [Apache-2.0](LICENSE)。适配自 AutoRSE 的数据安装脚本已保留来源与修改说明，详见 [第三方声明](THIRD_PARTY_NOTICES.md) 和 [许可核查](docs/licensing.md)。此许可不覆盖数据集、未分发权重、外部软件或第三方商标。

数据仅提供上游下载入口，使用前请核对数据卡及原始数据条款。GitHub 上传步骤见 [上传指南](docs/github-upload.md)。
