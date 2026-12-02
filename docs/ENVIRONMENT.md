# 本机环境记录

现有 Conda `llm` 环境可保留，不需要卸载重建。

- 本机：RTX 4060 Laptop 8 GB；正式训练资源：单张 RTX 4090 24 GB。
- 已验证的核心版本：Python 环境 `llm`、PyTorch 2.5.1+cu124、Transformers 5.2.0、Tokenizers 0.22.2。
- 当前已验证 PEFT 0.18.1、Accelerate 1.11.0、NumPy 2.4.6，可与现有 PyTorch/Transformers 完成微型 Qwen3+LoRA 训练及保存重载；版本记录在 `requirements.txt`。
- 本轮没有安装或修改本机依赖，也没有下载 4B 权重。本机 CPU 微型烟测不能替代 4090 上的 4B 显存、吞吐验证。
- 入口、数据保存和云端顺序见 [执行说明](RUNBOOK.md)。本机已准备分词训练包；正式训练等待 4090 上的检查通过。
