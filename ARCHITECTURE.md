# SenryuNeta 模型架构

## 模型配置

| 项目 | 配置 |
| --- | --- |
| 架构 | Qwen3 Decoder-only 稠密 Transformer |
| 规模参考 | MiniMind，8 层、768 隐藏维度 |
| 层数 | 8 |
| 隐藏维度 | 768 |
| 前馈层维度 | 2432 |
| 激活函数 | SwiGLU |
| 注意力 | 全因果注意力，GQA，8 个 Q 头、4 个 KV 头 |
| 每头维度 | 96 |
| 位置编码 | RoPE |
| 归一化 | RMSNorm、QK-Norm |
| 分词器 | Qwen/Qwen3-0.6B-Base 官方分词器 |
| 模型词表容量 | 151,936 |
| 权重共享 | 输入嵌入与输出层共享 |
| 上下文长度 | 1024 token，初期预训练使用 512 |
| 参数量 | 175,683,840，Transformer 主体 58,996,992 |

## 训练与算力

- 初始化采用随机权重，从零预训练。
- 训练采用 BF16 混合精度、AdamW、梯度累积，按显存需要开启梯度检查点。
- 本机 RTX 4060 Laptop 8 GB 用于开发、短跑训练、续训验证和生成评测。
- 租用 RTX 4090 24 GB 用于正式预训练、领域继续预训练、SFT 及后续偏好优化实验。
- 环境使用 Conda `llm`、PyTorch、Transformers、Tokenizers。

## 验证状态

已验证模型构建、Qwen 分词器编码还原、真实语料训练、检查点保存与新进程恢复。

RTX 4060 Laptop 上，序列长度 128、batch size 1、梯度累积 2、BF16 和梯度检查点配置下，4 次更新的峰值显存分配约 3.51 GiB。短跑数据量约 2.2 万 token，正式训练吞吐与更长序列的显存需另测。

## 参考

- [Qwen3 技术报告](https://arxiv.org/html/2505.09388v1#S2)
- [MiniMind 模型配置](https://huggingface.co/jingyaogong/minimind-3/blob/main/config.json)
- [Qwen 分词器固定版本](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da05741fc6420bf928f7e1eaacd5210b8a4c1b64)
