# 发布许可核查

核查日期：2026-12-11。核查公开上游文件，并与本地代码及拟上传清单交叉检查。

| 对象 | 核查结果 | 本项目处理 |
|---|---|---|
| AutoRSE代码 | 当前仓库与LICENSE明确Apache-2.0，第三方组件保留各自条款 | 保留原许可及上游声明 |
| 数据安装器 | 本地脚本为上游适配版，主要修改默认项目目录 | 加入显著修改说明及来源 |
| RankMixer架构 | 论文方法与本项目学习实现；AutoRSE声明其任务实现由维护者提供 | 引用论文和基准，不宣称官方实现或继承未知第三方许可 |
| Criteo-5M数据 | 上游数据卡明确没有整包统一再分发许可；原始Criteo版本条款未完整确认 | 仅给下载入口，所有数据排除上传 |
| 权重与原始工具日志 | 本地保留或历史云端记录 | 排除上传，不新增再分发许可 |
| 外部Python库、CLI、字体 | 未随源码打包 | 使用各自的安装与许可条款 |

项目代码选择Apache-2.0，与已确认适配代码的上游许可一致；不是将AutoRSE、数据或其他作者的成果重新声明为本项目所有。此次未就未知来源作出授权推定，也没有取得数据的新增使用或再分发许可。

证据来自公开main页面，未成功取得API提交编号；以下SHA256固定的是本次实际取得的文件字节，不冒充历史实验当时的上游版本：

- [autorse_LICENSE](https://raw.githubusercontent.com/Ray-Tiann/AutoRSE/main/LICENSE)：`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`
- [autorse_notices](https://raw.githubusercontent.com/Ray-Tiann/AutoRSE/main/THIRD_PARTY_NOTICES.md)：`5e53cfb04e5511d6c9fcb00c72a191db89e7692e60ed4e5aa5944b6be4f2a321`
- [data_card](https://huggingface.co/datasets/Ray0311/AutoRSE/raw/main/README.md)：`97f0607ff863af0152d3c81112ce94d31fd310f68702e153d3881d97227b6f7d`
- [upstream_installer](https://raw.githubusercontent.com/Ray-Tiann/AutoRSE/main/tools/install_public_data.py)：`5a67f9a96efc46152e16fce0910f31c0abd54919888f9c2e793a73b5cefd5182`

引用主来源：[AutoRSE许可](https://github.com/Ray-Tiann/AutoRSE/blob/main/LICENSE)、[上游第三方声明](https://github.com/Ray-Tiann/AutoRSE/blob/main/THIRD_PARTY_NOTICES.md)、[公开数据卡](https://huggingface.co/datasets/Ray0311/AutoRSE/blob/main/README.md)。

本记录覆盖已确认的项目来源和本次发布清单，不是对所有可能权利的法律保证。后续引入新代码、数据或论文图片时应再次核查并保留声明。
