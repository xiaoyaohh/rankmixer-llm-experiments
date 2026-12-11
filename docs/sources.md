# 来源与依赖

本项目是个人学习实现及其后续实验系统。`numeric_projection.py` 是已有个人 RankMixer 实践代码，不是官方实现的逐字复制，也不宣称完整官方复现。后续 Agent、可信 worker、规则检查、分析脚本复用本地已运行实现。

数据来源由 `install_public_data.py` 固定为 Hugging Face 数据集 `Ray0311/AutoRSE` 的公开 benchmark 包。外部来源定位：[公开数据](https://huggingface.co/datasets/Ray0311/AutoRSE)、[AutoRSE 论文](https://arxiv.org/abs/2610.37228)。这些是原项目记录的来源链接，此次没有做在线现状核验。

核心 Python 依赖为 PyTorch、NumPy、scikit-learn；HTTP API 使用标准库 urllib，不需要 OpenAI SDK。matplotlib 仅用于重新绘图。Linux 研究 Agent 还依赖 NVIDIA 驱动/CUDA、libseccomp.so.2、git、bash、flock、timeout；CLI 版需要 Codex CLI 0.147.0 可执行文件，部署时核验版本。项目不打包 CLI、Python runtime 或 API 凭据。

2026-12-11已核查AutoRSE当前代码采用Apache-2.0，数据安装器为其适配版本。项目已采用Apache-2.0并保留上游许可和第三方声明；数据没有统一再分发许可，继续排除上传。详见[许可核查](licensing.md)与[第三方声明](../THIRD_PARTY_NOTICES.md)。
