# 最终版本与证据追踪

本项目按实际运行证据选择版本，不按本机修改时间选择。公开结果见 `results/metrics.json`，归档和源码 SHA256 见 `results/provenance.json`。已有的原始归档、日志、数据和练习权重保留在本机，不属于拟上传内容；本地未核验到正式实验权重。

## 源码来源

五组历史方案以 `rankmixer-seed2025-protocol.tar.gz` 的 `sources/<方案>/numeric_projection.py` 与 `recipe.py` 为准。已逐字节核验：五组共十个文件全部等于 seed2025 结果包中实际执行的 `<方案>/source/` 副本。原版、runner 获胜方案和 CLI 获胜方案还分别与 seed2024 CLI 包的 `baseline/source/`、runner 包的 `run/trial_032/source/`、CLI 包的 `ee05a104d70d011ae6d06819/source/` 相同。

整理前 Agent 的 `runner.py`、`worker.py`、`sandbox_exec.py`、`candidate_policy.py` 和 `replicate_seed2025.py` 已核验与 seed2025 协议包顶层文件一致。整理后 `runner.py`、`worker.py`、`candidate_policy.py` 保持原样；隔离包装器、部署与复跑入口只做路径和启动兼容调整，历史原件保留在协议包中。正式实验由独立 worker 训练、重载检查点并重新计算 sklearn AUC。

整理前练习目录的 `train.py` 是最初上传版，缺少随机/Agent 搜索入口依赖的学习率、种子和独立输出参数。整理使用 `rankmixer_restore_overlay.tar.gz` 中的后续实践版，旧版保留在本地历史区。该练习入口与正式 Agent worker 的职责不同。

## 结果核验

六小时搜索 seed2024：runner 共 38 条候选记录，其中 32 条完成完整复评；CLI 共 57 条任务记录（包含短测与失败），其中 26 条完成完整复评。事件记录数与 summary 的 evaluated 数一致。首次超原版时间从启动目录中的秒级时间及复评事件时间计算：runner 90.443 分钟，CLI 24.256 分钟。

seed2025 五组均训练三轮、batch 2048、5862 步，再独立重载权重并对同一 500K 公开验证样本复评。五组 evaluation JSON、train JSON 和 summary 的 AUC 一致。原版 AUC 为 0.7878757005975238，runner_best 为 0.7922595811891485，cli_best 为 0.7935570720262293，features_only 为 0.7882112690504466，recipe_only 为 0.7942989737407725。

`features_only` / `recipe_only` 是人工构造的 seed2025 消融；`recipe_only` 的高分不能写成 Agent 原搜索记录。2025 是冻结配置复跑，不是第二次搜索。两套系统各只正式搜索一次，公开验证集反复用于选择；这些结果不能证明 AutoRSE 隐藏测试复现、统计显著性或 CLI 框架的因果优势。

## 原始证据

`local_only/archives/` 保留两份搜索结果包、seed2025 协议/结果包和具有独有内容的历史恢复包。`rankmixer_upload.tar.gz` 的全部九个成员已与原目录中的训练脚本、模型脚本和数据逐一核对 SHA256；它是可清除的重复上传中间产物。其他恢复包含不同阶段的实现或唯一历史日志，不能因文件名类似就判为重复。

归档中记录的云端检查点路径只是历史记录，不证明本机存在正式权重。此次整理未连接云端、未重新训练完整 GPU 实验。

## 补充：早期聊天助手直接实验

项目历程包含三种实验执行方式：聊天助手直接执行、DeepSeek加固定runner、DeepSeek加Codex CLI。其中只有后两种完成了同为六小时预算的正式搜索。早期阶段由当时聊天助手读日志、选择RMSprop预热假设、修改源码并通过SSH执行原版和候选各一次完整训练。原聊天后来将当时入口更正为ChatGPT Work；结果包不能确认底层模型具体名称，因此公开材料使用“聊天助手直接实验”，不把它与“Codex CLI驱动DeepSeek”混为一类。

早期原版AUC为0.7882280208180871，预热候选为0.7878594185967887，差值为−0.0003686022212984197，保留原版。两组seed2024、batch2048、三轮、各5862步；包内没有独立重载复评产物，应按训练记录中的最佳完整验证AUC报告。归档为本地 `codex_formal_seed2024_results.tar.gz`，其SHA256及指定成员见 [early_direct_experiment.json](../results/early_direct_experiment.json)。
