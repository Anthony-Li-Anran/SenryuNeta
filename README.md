# SenryuNeta

A tiny language model for Chinese internet humor, turning everyday moments, trending topics, and absurd situations into witty 5-7-5 verses.

## 项目方案

基于 Qwen3 稠密架构，复用 Qwen 官方分词器，从零训练约 1.76 亿参数的小型语言模型。按开发路线图逐步完成基础建设、预训练、后训练、强化学习、评测与发布。

## 实验资源

- 本机 RTX 4060 Laptop 8 GB，使用现有 Conda `llm` 环境。
- 按需租用 RTX 4090 24 GB 进行正式训练。

## 第一阶段验证

在项目根目录的 Conda `llm` 环境中依次运行：

```powershell
python prepare_data.py --documents 128 --sequence-length 128
python train.py --steps 2
python train.py --steps 4 --resume runs/smoke/checkpoint.pt
python generate.py
```

- `prepare_data.py` 从 ModelScope 获取 Qwen 官方分词器与 MiniMind 前 128 条语料，去除空文本和重复文档，按文档划分训练与验证集，再分词、添加 EOS 并拼接定长序列。来源与文件校验值保存在 `Data/processed/manifest.json`。
- `train.py` 使用 PyTorch DataLoader、BF16、梯度累积与梯度裁剪。`--steps` 是累计优化器更新次数，默认每步累积 2 个 batch，每个 batch 1 条序列。当前小规模验证使用固定学习率。
- 每 `--save-every` 步及训练结束时原子替换 `runs/smoke/checkpoint.pt`，保存模型、优化器、随机数状态和数据位置。续训会检查配置与数据是否一致。每步指标写入 `metrics.jsonl`。
- `generate.py` 加载检查点并进行贪心生成。几步训练用于验证流程，生成质量在正式训练阶段评估。
- 下载文件、处理结果和检查点由 `.gitignore` 排除。重新开始实验使用 `--output runs/新实验名`，避免覆盖已有检查点。

当前下载来源为 Qwen 的 ModelScope 官方仓库 `master` 分支，实际文件通过清单中的 SHA-256 标识。所需库版本见 `requirements.txt`。

## 第二阶段预训练试跑

使用独立数据目录与输出目录，从随机权重开始进行有界试跑：

```powershell
python prepare_data.py --documents 1024 --sequence-length 512 --output Data/processed/pilot512
python train.py --data-dir Data/processed/pilot512 --output runs/pretrain_pilot --steps 20 --warmup-steps 2 --decay-steps 20 --save-every 5
```

`--warmup-steps` 控制学习率预热，之后余弦衰减至峰值的 10%。`--decay-steps` 固定调度长度，恢复时保持相同参数并添加 `--resume runs/pretrain_pilot/checkpoint.pt`。该短跑用于确定 512-token 的显存和速度，正式预训练预算另行确定。

本机试跑已完成 20 步，训练 loss 从首步 12.16 到末步 9.69，最终验证 loss 为 9.59，峰值显存分配约 3.76 GiB。训练集共 155,136 token，本次实际处理 20,480 个输入 token；损失下降仅代表短跑正常，模型质量仍待正式训练评估。

后续本机实验使用 4096 条语料、512 token 序列、梯度累积 8，从随机权重训练 100 步：

```powershell
python prepare_data.py --documents 4096 --sequence-length 512 --output Data/processed/pretrain4096
python train.py --data-dir Data/processed/pretrain4096 --output runs/pretrain_100 --steps 100 --accumulation 8 --warmup-steps 10 --decay-steps 100 --save-every 50 --eval-every 50
```

同一验证集在第 0/50/100 步的 loss 为 12.0988 / 7.9137 / 7.7532。实际处理 409,600 个输入 token，含评估与保存耗时 142.85 秒（不含模型初始化），峰值显存分配约 3.76 GiB。此次语料截取自文件前部，结论限于本机短跑。验证历史和耗时分别写入 `validation_history.jsonl` 与 `timing.json`。

## 4090 预训练实验

在 AutoDL 的 RTX 4090 24 GB 上，从随机权重训练 1800 步。使用 MiniMind 前 50,000 条原始文档，按文档划分后得到训练集 45,000 条、验证集 5,000 条；训练集约 738 万 token。配置为序列长度 512、batch size 1、梯度累积 8、学习率预热 100 步、余弦衰减至第 1800 步，训练与验证从未混用。训练约 16.4 分钟（含验证与保存，不含启动准备），峰值 GPU 显存分配约 3.76 GiB。

| 更新步数 | 0 | 300 | 600 | 900 | 1200 | 1500 | 1800 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 验证 loss | 12.090 | 6.527 | 5.567 | 5.001 | 4.656 | 4.446 | 4.345 |

训练处理约 737 万输入 token，接近一次遍历训练集。末次以“今天下班以后”为提示词，贪心生成“今天下班以后，我感到非常高兴。”：模型已学到基本中文续写，但还未达到川柳或幽默生成目标。此阶段不能仅凭 loss 下降判断生成质量。

本机备份位于 `artifacts/pretrain50k/`，包含完整检查点、逐步指标、验证历史和耗时。检查点 SHA-256 为 `4931d8c06e0a509bd3ed344ca76502fc7b16a9c04cdf38d72bd4ae8d25ebff40`，已与云端核对一致。原始语料位于 `Data/raw/minimind_50000.jsonl`，处理后的数据和清单位于 `Data/processed/pretrain50k/`；已核对原始语料哈希及检查点记录的三个数据文件哈希。可以停止云端实例计费。下一步确定追加预训练的数据与预算。

## 项目资料

正式预训练入口为 `train_stage.py`；原 `train.py` 保留用于复现早期试跑。下一轮代码与启动流程见 [远程运行清单](REMOTE_RUN.md)，完整设计见 [预训练方案](PRETRAIN_PLAN.md)。最新约束为整个预训练阶段 5 小时以内，下一次云端窗口最多 4.5 小时；数据准备完成前不租用 GPU 等待。

在 Conda `llm` 环境中运行 `python model.py`，可创建随机初始化模型并查看参数量。模型配置位于 [configs/model.json](configs/model.json)，构建入口位于 [model.py](model.py)。

- [模型架构](ARCHITECTURE.md)
- [本轮评测协议与知识基线](EVALUATION_PROTOCOL.md)
- [开发路线图](ROADMAP.md)
- [数据资源目录](Data/Data_index.md)
