# 第三方来源与声明

## AutoRSE

来源：https://github.com/Ray-Tiann/AutoRSE

`install_public_data.py` 适配自上游 `tools/install_public_data.py`，受 Apache-2.0 许可约束。修改了默认安装根目录及帮助文字，并加入来源/修改说明。2026-12-11 对比发现，上游12个函数/类定义中11个的AST一致，唯一函数变化为 `parse_args` 的默认根目录及帮助文字。

上游许可和完整来源声明分别保存在 `third_party/AutoRSE/LICENSE` 与 `third_party/AutoRSE/THIRD_PARTY_NOTICES.md`。上游声明列出的其他任务实现不随本项目分发。上游框架许可不替代数据或其他来源的条款。

## RankMixer

架构参考论文：https://arxiv.org/abs/2507.15551

基准任务参考 AutoRSE 的 RankMixer 任务。模型与训练文件为本项目学习实现及其冻结实验变体；不声称字节跳动官方源码或工业数据复现。本仓库没有直接打包 `samxiex/RankMixer` 仓库文件；此次未能取得该仓库可核验的许可，不以其名称推定授权。引用论文不等于获得论文图像或任意第三方实现的再分发许可。本项目不包含论文截图。

## 数据与外部依赖

数据入口：https://huggingface.co/datasets/Ray0311/AutoRSE

上游数据卡没有授予整包统一的新许可；Criteo原始发布版本及再分发条款仍需向数据发布方确认。本项目不分发数据和权重，也不将项目 Apache-2.0 许可应用于数据。

PyTorch、NumPy、scikit-learn、matplotlib 和 Codex CLI 通过外部安装使用，保留各自条款。本项目不打包这些软件的源码、二进制或字体文件，不提供 DeepSeek API 使用授权。
