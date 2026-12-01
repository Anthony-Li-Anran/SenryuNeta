# 本机准备与远程启动

总预训练预算不超过 5 小时。下一次开机至关机最多 4.5 小时，扣除传输和环境准备，不自动追加。此文档是执行清单，不代表数据已经准备完成。

## 本机

```powershell
conda activate llm
python -m pip install -r requirements-data.txt
python -m unittest discover -s tests -v
python fetch_corpus.py --tokens 80000000 --output Data/raw/mixed
python prepare_corpus.py --input Data/raw/mixed --output Data/processed/mixed --tokens 80000000
```

候选池不够时会报错；明确增加候选池，不自动重复小数据或改变比例。数据集版本解析为 commit SHA，分散分片与行组采样；所有实际依赖版本由 `python -m pip freeze` 留在实验记录中。

检查 `audit_*.json`、来源分布、去重比例、样本质量和实际 token 数。确认使用的验证/测试范围及未覆盖的污染风险后，在处理目录写 `review.json`，记录 `ready: true`、`manifest_sha256` 和 `notes`。这个标记是数据审查记录，不能未经审查伪造。启动器会检查它与数据版本一致。

准备文件不进 Git：

- `Data/processed/mixed/`：train.npy、validation/test 文件、manifest.json、review.json。
- `artifacts/tokenizer/`：两份分词器文件。
- `artifacts/pretrain50k/checkpoint.pt`：已有检查点约 2.1 GB；原 AutoDL 数据盘上可能仍有 `runs/pretrain50k/checkpoint.pt`，先核对哈希再复用。

GitHub 解决代码同步，不能替代训练数据和检查点传输。优先复用远程持久盘；本机处理的数据仍需一次性安全传输，后续不用反复上传代码。不得将密码或大数据集放入仓库。

## 远程

在新目录克隆，保留之前的数据和训练结果，避免覆盖旧工程：

```bash
cd /root/autodl-tmp
git clone https://github.com/Anthony-Li-Anran/SenryuNeta.git SenryuNeta-git
cd SenryuNeta-git
python -m pip install -r requirements.txt
```

已有 PyTorch 2.5.1+cu124 的兼容镜像可复用；先检查版本，不为安装不必要的软件拖延 GPU 时间。远程只训练时不需要数据清洗依赖，也不需要 vLLM/SGLang。

将已准备数据放到持久盘。正式启动前记录开机时间、确认 GPU/磁盘、源检查点及数据哈希。下列 `--hours` 必须减去本次开机后已花费的时间：

```bash
python run_cloud.py \
  --data-dir /root/autodl-tmp/training-data/mixed \
  --checkpoint /root/autodl-tmp/SenryuNeta/runs/pretrain50k/checkpoint.pt \
  --output /root/autodl-tmp/training-runs/pretrain_next \
  --hours 4.0 --tokens 80000000
```

启动器限时调优、训练、保存，最后预留 15 分钟。`--hours 4.0` 仅为示例，不能在已经用掉大量准备时间后仍照抄。后台运行用平台终端或 tmux 保持会话，同时记录完整输出；不要重复启动同一实验。

中断后的严格恢复直接使用 `train_stage.py --resume ...`，同一数据、batch、学习率调度等必须一致，并传入剩余绝对截止时间。换数据阶段使用 `--init-from`；不要用恢复选项绕过一致性检查。

结束后校验并备份 checkpoint.pt、best.pt、日志和数据清单，然后在 AutoDL 控制台停止实例。脚本停止不会停止平台计费。

## 评估

```bash
python evaluate_checkpoint.py --checkpoint /path/to/checkpoint.pt --data-dir /path/to/mixed --output baseline.json
python evaluate_checkpoint.py --checkpoint /path/to/new/best.pt --data-dir /path/to/mixed --output final_validation.json --compare baseline.json
```

`--split test` 仅用于最终验收；bootstrap 以文档为单位。新旧模型必须使用同一 manifest；负的 NLL 差值表示改善。该评估不代替中文知识基准。

可用 `--export-hf artifacts/exported` 导出模型供 LM Evaluation Harness 使用，并从本地同版本 tokenizer 目录拷入 tokenizer.json、tokenizer_config.json。基准依赖、固定题目和协议尚需另行冻结，未运行前不得声称已通过知识能力验收。

## 代码对应知识点

- `fetch_corpus.py`：固定数据版本、跨分片及行组抽样，避免前缀偏差。
- `prepare_corpus.py`：跨来源去重、独立文档划分、按 token 控制配比；验证 padding 用 -100 排除。
- `train_stage.py`：梯度累积、新阶段与恢复的区别、学习率调度、best/latest 与有界训练。
- `benchmark_gpu.py`：保持有效 batch 不变，测量显存重算与并行 batch 的速度取舍。
- `run_cloud.py`：整个云端任务共享时间预算，不把每个子任务的上限相加。
