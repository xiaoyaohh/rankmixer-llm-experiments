# 推荐模型实验执行系统

这里保留两套已完成六小时搜索的系统：runner为LLM指导的固定流程实验工作流，CLI为限定任务内的代码优化Agent。当前未实现自主论文阅读、研究课题规划或跨项目知识库；复跑与消融由人工设计。`runner.py` 由 DeepSeek API 生成两个候选文件的补丁，控制器固定执行“短测、三轮训练、独立复评、晋级或保留原方案”。`cli_formal_autodl.py` 让 Codex CLI 0.147.0 驱动 DeepSeek，在独立工作区读写源码、使用终端和选择实验顺序；外部 GPU worker 负责冻结数据与训练、重载权重和验收。二者共享 `worker.py` 和候选源码约束。

本目录的运行器面向 Linux root + CUDA 环境。Windows 可以检查源码和运行项目的离线检查，但不支持低权限 GPU 执行器。历史实验环境为 Python 3.12、PyTorch 2.8.0+cu128、scikit-learn 1.9.1、单张 RTX 4090。系统还须提供 Bash、`git`、`setpriv`、`flock`、`nvidia-smi`、`libseccomp.so.2`，CLI 执行环境须支持其 Landlock 隔离选项。保留的 UID 为 worker 61037、旧 pilot 61038、正式 CLI 61039；不得让这些 UID 对应已有业务用户。

## 路径与部署

先在项目根目录配置实际部署环境。示例路径须换成新机器上的可执行文件：

```bash
export RANKMIXER_PROJECT="$PWD"
export RANKMIXER_PYTHON="$(command -v python3)"
export RANKMIXER_CODEX_BIN="$(command -v codex)"
export PATH="$(dirname "$RANKMIXER_PYTHON"):$PATH"
chmod 700 research_agent/sandbox_exec.py
"$RANKMIXER_CODEX_BIN" --version
```

`RANKMIXER_PROJECT` 缺省为脚本所在目录的上一级。Python 控制器缺省使用启动它的解释器；三个 Bash 入口缺省在 PATH 中查找 `python3`。把所选解释器的目录加入 PATH，供通用 shebang 使用；包装器仅依赖 Python 标准库，实际 GPU worker 始终使用预检复制并在 manifest 中登记的解释器及运行库。CLI 缺省在 PATH 中查找 `codex`，并在开始前检查版本 0.147.0。固定数据路径相对于项目根目录：`benchmark/tasks/rankmixer_task/environment/datasets/criteo5m/input`。

`RANKMIXER_PYTHON` 必须是包含完整 `lib/` 的 Python/Conda 前缀内解释器；运行器会复制它的运行库到 `/var/lib/rankmixer-research-runtime`，不能直接用只引用系统库的轻量 venv 代替。该 runtime 会同时保留数据只读副本，需要额外磁盘空间。它的 `manifest.json` 会核对原解释器与数据目录；已有 runtime 若来自不同部署会明确失败，应由使用者检查后处理。隔离进程的环境是白名单，DeepSeek 密钥不会传给训练进程。CLI 二进制及其父目录须允许低权限 UID 执行与遍历；不要把 CLI 只安装在 root 私有目录中。

## 原版检查点与搜索

两套搜索都先核验 `experiments/codex_formal_seed2024/baseline/` 中的原版源码、`run/baseline_best.pt` 与 `run/result.json`。本地证据包不包含正式权重。新部署如缺检查点，需在另行安排的 GPU 运行中重建原版；这会执行三轮训练，也可能安装冻结版本 scikit-learn：

```bash
bash research_agent/rebuild_baseline.sh
bash research_agent/preflight_autodl.sh
```

预检无需 API 密钥，但会准备只读运行库、执行四个 CUDA 批次，并在 500,000 条公开验证样本上独立复评原版检查点。运行器默认三轮训练、seed 2024、batch 2048；短测 AUC 只作诊断。若新机器重建结果和历史结果有差异，须记录新基线和环境，不能直接称为原权重复评。

固定顺序 Agent：

```bash
bash research_agent/launch_autodl.sh 21600
```

已有 `DEEPSEEK_API_KEY` 时启动器读取该环境变量；否则在终端隐藏输入。输出包含进程、日志、结果目录及停止命令。`runner.py --help` 提供直接运行参数。预算覆盖提案、排错、训练与评分，合格完整复评结果才可晋级。

Codex CLI Agent：

```bash
"$RANKMIXER_PYTHON" research_agent/cli_formal_autodl.py --check
"$RANKMIXER_PYTHON" research_agent/cli_formal_autodl.py --run
```

`--check` 会使用现有原版权重执行独立评分并从 CLI 隔离环境提交 CUDA 短测；`--run` 读取 `DEEPSEEK_API_KEY`，缺少时在终端隐藏输入，之后后台运行，预算固定 21,600 秒。每次只允许一个正式 CLI 监督器；启动前会检查 GPU 没有计算进程。`cli_formal_task.md` 保留了实际研究任务说明。

`cli_pilot.py` / `cli_pilot_task.md` 是早期 20 分钟连接验证组件，保留其历史输入输出。它依赖预先准备的低权限 `work/`、`home/` 和候选文件，不是新部署的一键入口。新部署的链路检查使用正式入口 `--check`。

## 冻结配置 seed 2025 复跑

`sources/` 和 `frozen_config.json` 来自已备份的 seed2025 协议包。五组为 baseline、runner_best、cli_best、features_only、recipe_only；最后两组是人工构造消融。先准备上述 CUDA 隔离 runtime，再执行：

```bash
"$RANKMIXER_PYTHON" research_agent/replicate_seed2025.py \
  --output-dir "$RANKMIXER_PROJECT/experiments/replication_seed2025_new"
```

该命令检查源码摘要、GPU 空闲及运行锁，按 seed 2025、三轮、batch 2048 训练五组并独立重载复评，可保存部分记录并继续。它不是第二轮 Agent 搜索。对现有输出目录恢复时，配置和源码摘要必须一致。

## 输出与证据

`summary.json` 为搜索或复跑汇总，`events.jsonl` 为固定顺序 Agent 事件流，CLI 的 `codex.jsonl` 为原始工具轨迹。候选目录保存源码快照、`change.diff`、训练结果及独立复评记录。运行中创建结果目录的 `STOP` 文件可停止当前搜索；正在运行的候选可能被终止，已验收最佳记录会保留。原始日志、完整归档、数据和检查点保存在本地区域并由 `.gitignore` 排除；GitHub 展示使用项目根 README 和整理后的结果摘要。

本次整理只执行本地检查，没有启动 GPU、调用 DeepSeek 或验证当前云实例。部署条件、接口兼容和新环境中的完整 GPU 预检仍需实际云端运行确认。
