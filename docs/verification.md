# 本地验证（2026-12-04）

发布补充（2026-12-11）：仓库已提供 `Source checks` GitHub Actions 工作流，使用 Python3.12 执行无训练依赖的源码/冻结哈希检查和发布文件扫描。实际运行状态以仓库 Actions 页面为准；不将该工作流作为 CUDA、完整训练或历史 AUC 重新计算的证据。发布扫描同时要求三个点号配置文件、许可证、第三方声明及工作流存在。

以下检查只针对本地整理，不等于历史 GPU 成绩重现。当前本地环境为 Python3.14.3、PyTorch2.15.0+cpu、NumPy2.5.4、scikit-learn1.9.1，与历史云端环境不同。

| 检查 | 命令 | 覆盖范围 |
|---|---|---|
| 冻结源码与模型 | `python scripts/check_project.py --models` | 五组组合/逐文件哈希、候选约束、语法、合成batch2前向反向、有限梯度、优化器参数完整无重叠；如有数据，检查4M/500K数组头 |
| 练习端到端 | `python scripts/check_practice.py` | 临时8行合成数据，run_trial传参、一轮一步CPU训练、结果文件、保存后独立重载与sklearn AUC一致；自动清理临时数据/新权重 |
| 历史证据 | `python scripts/verify_evidence.py` | 5归档SHA256（含早期助手直接对照）、10个冻结文件与实际执行副本、两次搜索32/26计数、五组seed2025独立复评及精确AUC |
| 上传文件边界 | `python scripts/check_release.py` | 临时Git元数据读取排除规则、拟上传清单、大文件与常见敏感模式检查，不改本项目Git状态 |
| Linux脚本语法 | `bash -n research_agent/launch_autodl.sh research_agent/preflight_autodl.sh research_agent/rebuild_baseline.sh` | 三个入口的Bash语法；不是Linux隔离或GPU实际执行 |

模型/练习检查已通过；练习合成AUC为0.375，仅说明结果读取与重载评分一致。归档审计确认五组冻结源码和实际执行源码逐字节一致，三个原版/赢家又与seed2024搜索包一致。本地结果JSON位于 `results/local_project_check.json`、`results/local_practice_check.json`、`results/evidence_check.json` 与 `results/release_check.json`，复跑会更新本地记录。

轨迹分析改为读取整理后的 `results/trajectory.json`，避免公开原始工具日志。已检查绘图入口语法；当前环境缺matplotlib，未重新渲染图，交付的是已有历史轨迹图。

仍需未来实际GPU环境验证：CUDA完整训练、只读runtime部署、libseccomp与CLI隔离兼容、Codex CLI0.147.0连接DeepSeek、正式检查点独立重算。正式权重当前仅有历史云端保存记录；此次没有连接云端、调用API、开机或付费训练。
