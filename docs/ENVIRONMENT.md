# 本机环境记录

现有 Conda `llm` 环境可保留，不需要卸载重建。

- 本机：RTX 4060 Laptop 8 GB；正式训练资源：单张 RTX 4090 24 GB。
- 已验证的核心版本：Python 环境 `llm`、PyTorch 2.5.1+cu124、Transformers 5.2.0、Tokenizers 0.22.2。
- `requirements.txt` 记录旧流程使用的版本，尚不代表新方案依赖已确认。
- 新基座确定后检查兼容性、显存和吞吐，再决定训练方式与依赖。
- 当前没有训练入口；不启动数据下载、模型训练或云端任务。
