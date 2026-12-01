# 本轮固定评测协议

适用：8000 万 token、70/20/10 混合语料的续训。训练前冻结；未通过不追加 GPU 时间。

## 文本建模

- 网页、口语各约 10 万有效预测 token；按文档分组，独立验证/最终测试。
- 同一分词器、512 上下文、相同预测位置；综合 NLL 权重网页 80%、口语 20%。
- 对新旧检查点做 1000 次文档级配对 bootstrap。综合及两类领域分别报告 NLL 差值与 95% 区间。
- “本轮有效”：综合差值区间上界 < 0，且两类领域点估计均不恶化。单领域区间跨零时明确说明该领域改善证据不足。
- 最终测试只在验证集选定 best 后使用；不能用最终测试挑选或修改检查点。

## 中文知识诊断

- 官方 CMMLU 版本：`d6e7b716d8ac694f38969a6c0407437d1fded799`。
- 每科 5 题、67 科；dev 335 题作诊断，test 335 题留作最终确认。固定随机种子 42，超过 511 token 的题目不纳入；题目文件及哈希保存在本机协议清单。
- 零样本；复用 LM Evaluation Harness 的 CMMLU 选项模板，不加聊天模板，不截断题目。比较 A/B/C/D 的条件概率；运行时验证它们均为单 token 且拼接边界不改变分词。
- 报告准确率、Wilson 95% 区间、选项分布、固定选多数选项的基线、四类答案的平均召回率（balanced accuracy）及分层 bootstrap 95% 区间。
- 知识能力最低证据：最终集 balanced accuracy 区间下界 > 25%，且普通准确率高于该集固定多数选项基线。只代表本小样本协议下超出简单猜测，不等于完整知识能力合格或官方榜单分数。
- 使用独立轻量评分入口，评分方式参考成熟框架；没有声称运行完整 LM Evaluation Harness。当前 Windows 环境的数据依赖问题不应拖延付费云端时间。

## 训练前实测

| 模型 | 正确数 | 准确率 | Balanced accuracy（95% 区间） |
| --- | ---: | ---: | --- |
| 已有 1800 步检查点 | 96/335 | 28.66% | 26.59%（24.40%～29.06%） |
| Qwen3-0.6B-Base 参考 | 161/335 | 48.06% | 47.67%（42.66%～53.06%） |

已有模型 306 次选择 A，不能据此声称已掌握知识。参考模型只验证评分流程和观察差距，不替换自训模型。最终测试尚未运行。

## 污染与复现边界

选定的诊断与最终题目、问题正文进入新语料排除清单，检查规范化子串和 MinHash 近重复。不能证明语义改写完全无污染，也不能撤销已有 MiniMind 检查点可能接触过的内容。

模型、题目和逐题输出不进入 Git；发布代码、来源和汇总。冻结的语料 manifest、模型哈希、协议哈希、软件版本随实验备份。语言建模和知识指标都通过后，仍需检查固定续写样例是否存在明显重复或断裂；幽默与五七五遵循属于后续阶段。

来源：[CMMLU 官方项目](https://github.com/haonan-li/CMMLU)、[Harness CMMLU 模板](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/lm_eval/tasks/cmmlu/_default_template_yaml)、[Balanced accuracy 定义](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html)。
