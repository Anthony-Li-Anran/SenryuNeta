# Mid-train 代码与执行说明

## 当前结果

本机 Conda `llm` 中完成 13 项协议/数据/评测测试；微型随机 Qwen3（2 层、hidden=32）完成 20 步 LoRA CPU 训练、冻结权重核验、保存重载。NLL 从 4.865730 降至 4.368844，重载相同。这只验证代码流程，不代表 Qwen3-4B 的效果、显存或吞吐。训练包含 1,999,886 个 token（相声 1,199,989、对话 399,985、通用 399,912）；领域验证与测试各 80 篇相声，通用验证与测试各 80 篇，原始组跨集合重叠为 0。`manifest.json` 记录精确哈希。

另有 `python -m slm.rehearsal`：在临时目录里用随机小 Qwen3 串起训练、LoRA 保存、Base 与适配后配对评测、验收报告及数据/模型归档，并验证归档内文件。该 CPU 演练通过；它不调用正式 CUDA 训练入口，不提供 4090 显存/速度或真实模型质量结论。短篇通用评测原本重复添加 EOS，已修正并重新生成训练包及 SHA256 归档。

已经改用 [FreedomIntelligence/crosstalk-generation](https://github.com/FreedomIntelligence/crosstalk-generation) 的完整相声剧本：原始 train 2948 篇、dev 368 篇，严格 UTF-8 解码与结构过滤后保留 train 2693、dev 365 篇。原始 zip 和规范化语料存本机 Git 忽略目录。配比为相声 60%、LCCC 对话 20%、Ultra-FineWeb 中文 20%；网页仅取内部 `SkyPile` 来源记录，并过滤开头明显带推广词的页面。远程 4B 显存、吞吐仍需实测。

已用本地 Qwen 分词器核对固定种子、每学科 10 题的 CMMLU 670 题子集：1-shot 提示最长 400 token，无超出 1024 的样本。未运行模型答题或查看模型测试成绩；云端仍会用官方 4B 分词器复核全部输入。

## 代码对应知识点

| 入口 | 功能 |
|---|---|
| `slm/corpus.py`、`slm/audit.py` | 从完整相声剧本和已有本地数据提取规范语料，记录文件哈希及结构质量检查 |
| `slm/benchmarks.py` | 从官方文件冻结 CMMLU 每学科 10 题（1-shot）及 HumorWB test（文本、0-shot） |
| `slm/prepare.py` | 按原始组隔离集合、精确/近重复排除、按 token 混合、记录文件哈希；来源/质量审查不过则拒绝 |
| `slm/engine.py` | Transformers 提供 Qwen3，PEFT 注入 LoRA；按有效 token 累积梯度；独立文档 NLL 与候选答案概率评分 |
| `slm/protocol.py` | 相对改善早停、连续达标停止、通用退化保护、截止时间与数据防改校验 |
| `slm/cloud.py` | 固定 revision 下载、云端烟测、吞吐/评测开销估计；失败不自动调方案 |
| `slm/train.py` | 一次正式训练、周期验证；仅用验证集选检查点，不接触测试分数 |
| `slm/evaluate.py` | 锁定一个检查点，Base 与适配模型配对测试、bootstrap 区间与验收报告 |
| `slm/backup.py` | 连同精确训练包、选定适配器和日志一起归档并生成 SHA256；仍需复制到实例外并校验 |
| `slm/execute.py` | 一次运行正式训练与最终评测；训练失败或评测失败时仍尝试本地归档 |

LoRA 冻结基座权重但仍需经过基座前向和反向传播，所以训练时间不能按可训练参数比例直接缩小。训练 packing 用 EOS 分隔文档，允许跨文档因果注意力；评测按独立文档，1024 长度、相邻窗口重叠 1 token，每个目标只计一次，两次模型评测口径相同。

## 本机验证

在项目根目录、Conda `llm` 执行：

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
python -m unittest discover -s tests -v
python -m slm.smoke
python -m slm.rehearsal
```

未安装新依赖。锁定现有版本见 `requirements.txt`；远程须检查 Python/CUDA/PyTorch 相容性，再安装，不应先覆盖云平台已有 GPU 驱动。无需 vLLM、SGLang、FlashAttention 自定义编译。

## 正式输入契约

规范化 JSONL 每条包含 `text, source, category, source_id, group_id, split_hint`。source/category 分别为官方完整相声剧本/crosstalk、LCCC/dialogue、Ultra-FineWeb/general。原始剧本 train/dev 分别标 train/test；`group_id` 指整篇剧本，不按切片拆组。

质量审查 JSON 包含 `input_sha256` 及三类来源记录，分别采样 50 条做可重现的结构规则检查。当前审查是自动检查，**不等同于 50 条人工语义质检**；人工抽样发现须另行记录，不得以代码通过宣称语义质量达标。相声剧本可能涉及原作者版权，原始文本及训练权重不进 Git。

```bash
python -m slm.corpus --crosstalk-dir Data/raw/crosstalk_official --dialogue Data/raw/mixed/dialogue.jsonl --web Data/raw/mixed/web.jsonl --output Data/processed/midtrain_canonical.jsonl
python -m slm.benchmarks --cmmlu artifacts/cmmlu-source/data --humor-data Data/raw/humorwb/weibo_data.json --humor-mask Data/raw/humorwb/weibo_data_mask.json --output Data/processed/benchmarks.json
python -m slm.audit --input Data/processed/midtrain_canonical.jsonl --output artifacts/source_audit.json
python -m slm.prepare --input Data/processed/midtrain_canonical.jsonl --benchmarks Data/processed/benchmarks.json --audit artifacts/source_audit.json --tokenizer artifacts/tokenizer --output Data/processed/midtrain
```

以上真实输入已在本机生成；重复执行时选择新输出目录，不能覆盖固定的训练包或 benchmark。原始和规范化语料留本机，远程只上传已分词的 `Data/processed/midtrain` 与仓库代码。审查和配置哈希保存在包内 manifest。

## 云端顺序（数据通过后，用户提供连接）

模型权重约 8.05 GB，含依赖、数据、缓存及检查点建议可用磁盘至少 30 GB。记录实例实际开机时间；`start-window` 必须开机即执行，不能训练开始才计时。若连接延迟，命令加 `--started-at <实际开机的 Unix 秒数>`；不能靠删除记录重新计时。

```bash
python -m slm.cloud start-window --output artifacts/cloud_window.json
python -m slm.cloud download --window artifacts/cloud_window.json --output artifacts/qwen3-4b-base
python -m slm.cloud preflight --window artifacts/cloud_window.json --model artifacts/qwen3-4b-base --data Data/processed/midtrain --output runs/preflight
python -m slm.execute --model artifacts/qwen3-4b-base --data Data/processed/midtrain --window artifacts/cloud_window.json --readiness runs/preflight/readiness.json --output runs/midtrain --backup artifacts/midtrain_backup.tar.gz
```

每条成功并核对结果才执行下一条，不使用无条件串联启动。正式训练从原始 Base 开始，丢弃烟测 adapter。训练输出目录不可覆盖；最终测试锁禁止重复看测试结果换检查点。即使训练或评测报错，执行入口也会尝试把已产生的运行记录与精确数据包归档；故障后不要自动删锁重跑，先报告。

截止时间在每次计算/评测前检查，正在运行的单次 GPU kernel 不能瞬间中断，因此保留备份余量；程序停止不等于实例关机。下载由子进程执行，达到截止时间会终止下载进程。训练不自动恢复或追加预算。结束后将归档和校验文件复制到本机/持久存储，验证 SHA256，再核对平台停机状态。

## 第二轮 Mid-train

使用 [第二轮方案](MIDTRAIN_RETRY_PLAN.md) 和 `configs/midtrain_retry.json`。冻结包复用上一轮训练文件与 benchmark 的字节，只替换验证集和独立测试集。新领域数据按长度匹配，每个集合各 120 篇。独立测试域 NLL 改善点估计至少 3%，配对区间下限至少 2%，通用退化区间上限至多 3%。

本机更新包的入口如下。输出目录须为新目录，冻结后保留数据包与哈希。

```powershell
python -m slm.prepare_retry --canonical Data/processed/midtrain_canonical.jsonl --previous Data/processed/midtrain --official-train-archive Data/raw/crosstalk_official/train_raw.zip --tokenizer artifacts/tokenizer --output Data/processed/midtrain_retry
python -m slm.rehearsal --retry
```

云端解包到 `Data/processed/midtrain_retry`，先校验压缩包 SHA256。以实际开机时间设置 `BOOT_EPOCH`。可核验复用上一轮原始权重目录，如果缺失再执行固定 revision 下载。日志、预检与结果使用第二轮专用路径。

```bash
CFG=configs/midtrain_retry.json
WINDOW=artifacts/cloud_window_retry.json
MODEL=artifacts/qwen3-4b-base
DATA=Data/processed/midtrain_retry
python -m slm.cloud start-window --config "$CFG" --output "$WINDOW" --started-at "$BOOT_EPOCH"
# If the pinned model files and download_manifest.json are missing:
# python -m slm.cloud download --config "$CFG" --window "$WINDOW" --output "$MODEL"
python -m slm.cloud preflight --config "$CFG" --window "$WINDOW" --model "$MODEL" --data "$DATA" --output runs/preflight_retry
python -m slm.execute --config "$CFG" --window "$WINDOW" --model "$MODEL" --data "$DATA" --readiness runs/preflight_retry/readiness.json --output runs/midtrain_retry --backup artifacts/midtrain_retry_backup.tar.gz
```

逐项核对后执行，预检通过且训练估算仍在剩余窗口内才开训。阶段 75 分钟上限含开机准备、预检、训练、最终评测、归档和传输。正式训练含验证最多 30 分钟，训练前预留 20 分钟给最终评测与备份。达到通过条件或预算上限后，下载并核验归档，再关机。

## 第三轮 Mid-train（WSD 对照）

用 [第三轮方案](MIDTRAIN_ROUND3_PLAN.md) 里的固定配置。从第二轮数据目录生成第三轮目录，训练、验证、独立测试、benchmark 及审计文件逐字节复用。新的 manifest 绑定 WSD 配置和第二轮 manifest 的 SHA256。第二轮测试保持封存，第三轮只在有合格检查点时进行最终评测。

```powershell
python -m slm.prepare_round3 --source Data/processed/midtrain_retry --output Data/processed/midtrain_round3
python -m slm.rehearsal --round3
```

校验第三轮数据压缩包的 SHA256，再解包到 `Data/processed/midtrain_round3`。可在原实例核验复用固定版本的 Base 和依赖环境。使用实际开机时间设置 `BOOT_EPOCH`，各路径单独记录。

```bash
CFG=configs/midtrain_round3.json
WINDOW=artifacts/cloud_window_round3.json
MODEL=artifacts/qwen3-4b-base
DATA=Data/processed/midtrain_round3
python -m slm.cloud start-window --config "$CFG" --output "$WINDOW" --started-at "$BOOT_EPOCH"
python -m slm.cloud preflight --config "$CFG" --window "$WINDOW" --model "$MODEL" --data "$DATA" --output runs/preflight_round3
python -m slm.execute --config "$CFG" --window "$WINDOW" --model "$MODEL" --data "$DATA" --readiness runs/preflight_round3/readiness.json --output runs/midtrain_round3 --backup artifacts/midtrain_round3_backup.tar.gz
```

预检会核对分词、245 步总更新数、20 步 LoRA 运行、保存重载和预算。前一步通过后再执行下一步。正式日志 `metrics.jsonl` 记录每步进入更新前的学习率，按第 40、80、120、160、200、240、245 步的领域和通用 NLL 与第二轮对照。云端总窗口 60 分钟，正式训练含验证上限 25 分钟，预留至少 20 分钟做最终评测和备份。核验本机归档后关闭云端实例。

## 网络幽默版 Mid-train

见[网络幽默版方案](MIDTRAIN_ONLINE_PLAN.md)。源数据文件名、修订和 SHA256 固定在 `configs/midtrain_online.json`，按 `python -m slm.prepare_online --help` 指定本机输入。每组固定抽样，由 `slm.review_round4` 根据逐条复核决定能否封包。当前候选包的质量报告为 `not_passed`，本轮止于本机准备。
