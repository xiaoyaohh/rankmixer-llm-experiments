# GitHub上传步骤

使用与本说明同时更新的纯上传副本，勿上传本地完整版里的数据、权重或原始归档。项目已包含README、.gitignore和Apache-2.0 LICENSE。

## 1. 创建空仓库

打开 https://github.com/new 并登录自己的账号。仓库名建议 `rankmixer-llm-experiments`。描述可填 `LLM-guided RankMixer optimization: a fixed workflow and a tool-using coding agent, with verified experiments.`。首次可选Private检查，确认后再改Public。

不要自动添加README、.gitignore或License，本地文件已经准备好。点击Create repository。

## 2. 上传纯副本

本副本不足100个文件，且每个文件小于25MiB，可使用网页上传。空仓库页面点击 `uploading an existing file`；已有文件时选择Add file / Upload files。

在资源管理器打开纯副本根目录，全选里面的文件和子目录并拖入上传区域。不要把外面的rankmixer文件夹作为额外一层。确认根目录直接出现README.md、LICENSE、NOTICE、.gitignore、train.py和research_agent/；检查隐藏/点号文件也在列表内。

提交说明可填 `Initial release: verified RankMixer experiments`，再提交。网页上传不应用.gitattributes，所以本副本已检查Python及Shell脚本为LF行尾。以后持续开发建议使用Git或GitHub Desktop。

## 3. 上传后核对

检查README、图与PPT链接，确认没有benchmark/、local_only/、.env、.pt或原始.tar.gz。许可证应显示Apache-2.0。

## 4. 验证下载版本

将GitHub代码克隆或下载至一个新的空目录，在已有合适Python环境中运行：

```bash
python scripts/check_project.py
python scripts/check_practice.py
```

上述为本地源码及合成CPU检查，不调用API，也不会重跑六小时GPU搜索。`scripts/verify_evidence.py`需要本地保留的原始证据包，纯GitHub副本不包含它们，不能在缺少归档时用它验证历史成绩。

官方说明：[创建仓库](https://docs.github.com/en/repositories/creating-and-managing-repositories/quickstart-for-repositories)、[网页上传文件](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)。
