# 预训练数据选型与配比调研

日期：2026-11-30。结论为下一轮设计建议，未启动数据批处理或训练。

## 推荐组合

下一轮按清洗后 Qwen token 混合：70% Ultra-FineWeb 中文网页，20% Ultra-FineWeb-L3 中文多风格改写，10% LCCC-base 训练集。MiniMind 本轮新增数据占比为 0%，保留已有模型与历史验证记录，不推倒重训。

70/20/10 是根据“自然中文为主、合成文本受控、少量口语适配”制定的工程起点，文献没有证明这一精确比例最优。按最新 5 小时总预算，取消与 90/0/10 的独立对照，只评价整体续训收益，不单独宣称蒸馏有效。

按 8000 万训练 token 规划，对应 5600 万网页、1600 万改写、800 万口语。尽量使用不同文档；实际清洗后数量决定可用预算，不能仅凭仓库总量认定本地语料充足。云端时间上限优先于 token 目标。

## 证据与取舍

| 来源 | 已核查事实 | 决定 |
| --- | --- | --- |
| Ultra-FineWeb zh | 有专门中文筛选论文、质量分数和来源字段；中文上游覆盖多个已有中文语料；有训练效果比较 | 首选主干，但必须去广告、残缺文本与跨来源重复 |
| Ultra-FineWeb-L3 zh multi_style | 官方说明由 MiniCPM4/Qwen3 对网页改写；实际接口字段为 uid/content/style | 20% 合成补充候选，不运行自己的大规模教师生成 |
| LCCC-base | 原作者项目公开清洗流程；镜像提供 train/valid/test，真实社交口语 | 10% 口语补充，保留整个会话，处理分词空格 |
| FineWeb-Edu-Chinese-V2.1 | 有分数分组；与 Ultra-FineWeb 上游有重叠，公开预览也有网页噪声 | 主干备选；不以两个仓库名声称来源完全独立 |
| CCI3 | 公开说明存在文件访问条件 | 非本轮必要依赖，避免为获取重复上游增加流程 |
| ChineseWebText2.0 | 有质量、领域、毒性标签；网页预览的 2k test 不是完整预训练池 | 备选，不误把预览测试集当训练数据 |
| MiniMind mini | 小模型复现方便；本地样本有问题/回答粘连和错误解释 | 本轮不再扩大，用作历史基线 |
| NaturalConv | 原作者注明非商业用途；相关背景原文另需获取 | 暂不增加该来源，控制许可与获取复杂度 |
| CFunSet | 实际包含 instruction/input/output 和幽默原因解释 | 留给后续任务拆分、SFT 与领域材料审查，不整库拼入基础训练 |
| chinese-joke | 页面显示约 1.6 万条，但正文说明为空、预览失败 | 暂不纳入，不能凭名称担保质量 |
| TCDATA/ruozhiba | 可见标题/摘要重复、版务贴、残缺标题；卡片标注非商业许可 | 领域适应候选，先核查来源条款并过滤，不现在强配 5% |

代码仓库许可不能自动替代原始数据许可。L3 卡片同时含禁止未经授权原样镜像等附加声明；只提供来源与处理脚本，不计划重分发原始语料，发布模型时再次核对适用条款。

## 已做的样本检查及边界

通过公开数据接口读取 Ultra-FineWeb zh 的第 0、10000、1000000 附近各 5 条及第 10000000、50000000 附近各 3 条，共 21 条记录；L3 multi_style 的开头 5 条及第 1000000 附近 3 条，共 8 条。工具输出部分截断，检查重点为显示的内容与字段，不能把这些记录记作已逐字审核通过。

观察到网页中的保险营销、产品广告、图像依赖与尾部引流；部分这些文本分数超过 0.9，说明 score 不是事实正确率或适用性保证。不同位置出现 Tele、ChineseWebText 等来源，不能简单只取前部。

L3 文本整体形式更像连续文章，但样本也包含广告改写、残缺试题以及同一段关于概念提出年份前后不一致的表述。因此它是补充候选，不是自动获得“高质量”的替代主干。

本次是选型级调查，未计算全库坏样本比例，未完成分片下载测速或清洗后 token 统计。选型依据为原作者方法、实际可读样本和项目资源约束；训练效果仍须项目内验证。

## 低成本准备方式

- Ultra-FineWeb 仅选 default/zh 与 data/ultrafineweb_zh；已见目录约 324 GB、256 个分片、单片约 1.27 GB。先固定版本，跨分片读取行组或流式抽样，不下载整个仓库。网络不支持高效范围读取时下载少数分散分片，先报告实际流量。
- L3 选 Ultra-FineWeb-L3-zh-Multi-Style-Synthetic，避免默认加载英文 QA。官方 token 量使用 MiniCPM5 tokenizer 统计，项目配额必须重新用 Qwen 计算。
- LCCC 选 base/train；当前实现从去重后的会话按固定哈希保留内部验证/测试，未接入官方 valid/test，不声称具有官方评测可比性。中文分词空格先抽查再还原，保留英文词间空格、数字和有效标点；用换行分隔轮次，不直接粘连。
- 正式下载准备前，用固定随机抽样审查每个来源约 100 条完整记录，输出规则和保留率。该步骤在本机完成；云端训练前提供实际可用 token、数据版本、抽样位置与校验值。

## 清洗与划分

网页和改写数据：清除模板尾部；纯产品广告、严重缺图、孤立选项、乱码与明显拼接破损整条剔除。不能仅靠提高 score 阈值处理这些问题。保留正常故事、日常生活和科普文章，不机械排除所有含商品词的文本。

完全去重、近重复检测、长文单篇贡献限制都按 token 预算统计。对不同 source、长度段、分片分层抽样；不另设未经验证的来源百分比，先检查实际分布并防止单源支配。

L2 原文与 L3 改写可能同源。uid 只能用于 L3 内部识别，不能假定可与 L2 一一匹配。验证/测试优先来自独立原始来源，另做相似度排查；无法追溯原文时记录残余污染风险，不把随机切分的 L3 当作完全独立测试。

## 与幽默目标的衔接

下一轮先确保中文与生活口语底座，不强行使用质量/许可未核实的幽默数据。幽默材料准备好后单独进入领域适应：建议通用回放 60%、生活表达 30%、审核后的幽默 10%，而非立即增加到 20%。按可用独立文本量约束占比，不足部分回补通用语料并报告。五七五配对及教师解释主要留在 SFT。

## 主要来源

- [Ultra-FineWeb 论文](https://arxiv.org/abs/2505.05427)
- [Ultra-FineWeb 数据说明](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)
- [中文分片目录](https://huggingface.co/datasets/openbmb/Ultra-FineWeb/tree/main/data/ultrafineweb_zh)
- [Ultra-FineWeb-L3 官方说明](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3/raw/main/README.md)
- [LCCC 原作者项目](https://github.com/thu-coai/CDial-GPT)
- [LCCC 数据与拆分](https://huggingface.co/datasets/silver/lccc)
- [FineWeb-Edu-Chinese-V2.1](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1)
- [NaturalConv](https://github.com/naturalconv/NaturalConvDataSet)
- [CFunSet](https://huggingface.co/datasets/ZhenghanYU/CFunSet)
- [弱智吧候选](https://huggingface.co/datasets/TCDATA/ruozhiba)
