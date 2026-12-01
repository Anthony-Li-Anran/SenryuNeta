# SenryuNeta 数据资源目录

本文件仅保留候选资源索引，不代表已选定、质量已核查或需要下载。新路线的数据选择等待讨论。

## 1. 基础预训练语料

| 数据集 | 内容 | 来源 |
|---|---|---|
| MiniMind Dataset | 基础预训练、SFT、DPO、RLAIF | [Hugging Face](https://huggingface.co/datasets/jingyaogong/minimind_dataset) |
| 匠数大模型数据集 | 中英文文本与指令 | [ModelScope](https://www.modelscope.cn/datasets/deepctrl/deepctrl-sft-data) |
| FineWeb-Edu-Chinese-V2.1 | 高质量中文网页 | [Hugging Face](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1) |
| Ultra-FineWeb | 高质量中英文网页 | [Hugging Face](https://huggingface.co/datasets/openbmb/Ultra-FineWeb) |
| CCI3-Data | 中文互联网文本 | [Hugging Face](https://huggingface.co/datasets/BAAI/CCI3-Data) |
| ChineseWebText2.0 | 中文网页文本 | [Hugging Face](https://huggingface.co/datasets/CASIA-LM/ChineseWebText2.0) |
| SkyPile-150B | 大规模中文预训练语料 | [Hugging Face](https://huggingface.co/datasets/Skywork/SkyPile-150B) |
| FineWeb-2 | 多语言网页文本 | [Hugging Face](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) |
| CulturaX | 多语言清洗文本 | [Hugging Face](https://huggingface.co/datasets/uonlp/CulturaX) |
| MNBVC | 中文帖子、聊天、笑话、台词 | [GitHub](https://github.com/esbatmop/MNBVC) |
| CLUECorpus2020 | 中文通用语料 | [GitHub](https://github.com/CLUEbenchmark/CLUECorpus2020) |
| Chinese Corpus | 百科、新闻、问答、书评 | [GitHub](https://github.com/brightmart/nlp_chinese_corpus) |

### MiniMind 数据文件

- [MiniMind 项目](https://github.com/jingyaogong/minimind)
- [Hugging Face 数据仓库](https://huggingface.co/datasets/jingyaogong/minimind_dataset)
- [ModelScope 数据仓库](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files)

| 文件 | 大小 |
|---|---:|
| pretrain_t2t_mini.jsonl | 1.2 GB |
| pretrain_t2t.jsonl | 10 GB |
| sft_t2t_mini.jsonl | 1.6 GB |
| sft_t2t.jsonl | 14 GB |
| dpo.jsonl | 53 MB |
| rlaif.jsonl | 24 MB |
| pretrain_hq.jsonl（历史版本） | 1.6 GB |

## 2. 中文对话语料

| 数据集 | 内容 | 来源 |
|---|---|---|
| LCCC | 大规模中文短文本对话 | [Hugging Face](https://huggingface.co/datasets/silver/lccc) |
| NaturalConv | 中文多轮自然对话 | [GitHub](https://github.com/naturalconv/NaturalConvDataSet) |
| KdConv | 知识驱动多轮对话 | [GitHub](https://github.com/thu-coai/KdConv) |
| Douban Conversation | 豆瓣多轮对话 | [GitHub](https://github.com/MarkWuNLP/MultiTurnResponseSelection) |
| BELLE Chat | 中文合成角色对话 | [Hugging Face](https://huggingface.co/datasets/BelleGroup/generated_chat_0.4M) |
| Chinese Chatbot Corpus | 微博、贴吧、影视对白 | [GitHub](https://github.com/codemayq/chinese-chatbot-corpus) |
| OpenDomainDialogCorpus | 中文开放域对话 | [GitHub](https://github.com/Aman-4-Real/OpenDomainDialogCorpus) |

## 3. 中文网络评论

| 数据集 | 内容 | 来源 |
|---|---|---|
| BilibiliDatasets | 约500万条B站评论 | [GitHub](https://github.com/IgarashiAkatuki/BilibiliDatasets) |
| HumorWB | 微博幽默评论及上下文 | [GitHub](https://github.com/zzyjerry/HumorWB) |
| SinaSarc | 微博讽刺评论 | [GitHub](https://github.com/yiyepianzhounc/SinaSarc) |
| Chinese Sarcasm Dataset | 中文讽刺文本 | [GitHub](https://github.com/zhstattem/dataset) |
| Comment1000 | 人工标注微博评论 | [GitHub](https://github.com/LIUZIPEI-RYUSHIHAI/comment1000) |
| Gossiping Chinese Corpus | PTT论坛语料 | [GitHub](https://github.com/zake7749/Gossiping-Chinese-Corpus) |
| ZHIHU-16K | 知乎相关文本 | [GitHub](https://github.com/nlgandnlu/ZHIHU-16K) |
| Chinese NLP Corpus | 微博、豆瓣、商品评论 | [GitHub](https://github.com/OYE93/Chinese-NLP-Corpus) |
| MCSH | 中文多模态讽刺与幽默 | [GitHub](https://github.com/SYF111/MCSH) |

## 4. 中文幽默语料

| 数据集 | 内容 | 来源 |
|---|---|---|
| CFunSet | 中文幽默生成、笑话、相声 | [Hugging Face](https://huggingface.co/datasets/ZhenghanYU/CFunSet) |
| Chumor | 中文幽默理解 | [Hugging Face](https://huggingface.co/datasets/dnaihao/Chumor) |
| HumorWB | 社交媒体幽默 | [论文](https://aclanthology.org/2024.lrec-main.908/) |
| ChinesePun | 中文双关生成 | [论文](https://aclanthology.org/2024.findings-acl.51/) |
| ChineseHumorSentiment | 中文幽默检测 | [GitHub](https://github.com/liuhuanyong/ChineseHumorSentiment) |
| Chinese Joke | 中文笑话 | [Hugging Face](https://huggingface.co/datasets/notsobad9527/chinese-joke) |
| Humor Vote | 带人工投票的幽默数据 | [Hugging Face](https://huggingface.co/datasets/Young25/Humor_Vote) |
| Telling the Whole Story | 中文笑话与幽默机制 | [论文](https://aclanthology.org/D19-1673/) |
| Pun2Pun | 中英双关语 | [GitHub](https://github.com/rexera/Pun2Pun) |
| 弱智吧语料 | 荒诞、谐音、抽象幽默 | [Hugging Face](https://huggingface.co/datasets/TCDATA/ruozhiba) |

## 5. 中文互联网梗

| 数据集 | 内容 | 来源 |
|---|---|---|
| zh-meme-sft-8k | 中文网络梗指令数据 | [Hugging Face](https://huggingface.co/datasets/GaryYang123/zh-meme-sft-8k) |
| CHIME | 中文网络梗解释与评测 | [GitHub](https://github.com/yuboxie/chime) |
| Chinese Meme Dict | 中文网络梗词典 | [GitHub](https://github.com/re-skylar/chinese-meme-dict) |
| meme_chn | 中文表情包及使用语境 | [Hugging Face](https://huggingface.co/datasets/YZhao09/meme_chn) |
| MemeXGen | 跨文化网络梗 | [Hugging Face](https://huggingface.co/datasets/AIM-SCU/MemeXGen) |
| CXK IKUN Dataset | 特定网络梗对话 | [Hugging Face](https://huggingface.co/datasets/IKUN-LLM/CXK_IKUN_Dataset) |
| Chinese Slang Dataset | 中文俚语与流行表达 | [Website](https://hearmandarin.com/datasets/chinese-slang/) |

## 6. 中文五七五俳句语料

### 网络来源

- [B站：MOJi辞書](https://search.bilibili.com/all?keyword=MOJi辞書)
- [B站：俳句大赛](https://search.bilibili.com/all?keyword=俳句大赛)
- [B站：最上川](https://search.bilibili.com/all?keyword=最上川)
- [B站：五七五俳句](https://search.bilibili.com/all?keyword=五七五俳句)
- [B站：抽象俳句](https://search.bilibili.com/all?keyword=抽象俳句)
- [百度贴吧](https://tieba.baidu.com/)
- [小红书](https://www.xiaohongshu.com/)
- [微博](https://weibo.com/)

### 参考资料

- [澎湃新闻：我们为什么写起了俳句](https://www.thepaper.cn/newsDetail_forward_30761791)
- [虎嗅：中文互联网俳句文化](https://m.huxiu.com/article/4303383.html)
- [Bilibili草根诗词研究](https://so08.tci-thaijo.org/index.php/cikkuhygj/article/view/5597)

### 自建数据

- SenryuNeta-Corpus
- 真实事件与俳句评论对
- 人工原创俳句
- 教师模型合成俳句
- 多轮反馈与修改数据
- 幽默偏好数据
- 独立评测数据

## 7. 指令微调数据

| 数据集 | 内容 | 来源 |
|---|---|---|
| COIG | 中文指令数据 | [Hugging Face](https://huggingface.co/datasets/BAAI/COIG) |
| COIG-CQIA | 中文高质量指令 | [Hugging Face](https://huggingface.co/datasets/m-a-p/COIG-CQIA) |
| Magpie-Qwen2-Pro-200K-Chinese | 中文合成指令 | [Hugging Face](https://huggingface.co/datasets/Magpie-Align/Magpie-Qwen2-Pro-200K-Chinese) |
| BELLE 500K | 中文指令 | [Hugging Face](https://huggingface.co/datasets/BelleGroup/train_0.5M_CN) |
| BELLE 2M | 中文指令 | [Hugging Face](https://huggingface.co/datasets/BelleGroup/train_2M_CN) |
| Firefly | 中文多任务指令 | [Hugging Face](https://huggingface.co/datasets/YeungNLP/firefly-train-1.1M) |
| Alpaca GPT4 ZH | 中文指令 | [Hugging Face](https://huggingface.co/datasets/llamafactory/alpaca_gpt4_zh) |
| Infinity-Instruct | 大规模指令数据 | [Hugging Face](https://huggingface.co/datasets/AI-ModelScope/Infinity-Instruct) |
| Chinese-Instruct | 中文指令集合 | [Hugging Face](https://huggingface.co/datasets/lcccher/Chinese-Instruct) |

## 8. 偏好与奖励数据

| 数据集 | 内容 | 来源 |
|---|---|---|
| COIG-P | 中文偏好数据 | [Hugging Face](https://huggingface.co/datasets/m-a-p/COIG-P) |
| UltraFeedback Chinese | 中文多维反馈 | [Hugging Face](https://huggingface.co/datasets/opencsg/UltraFeedback-chinese) |
| Chinese DPO Pairs | 中文偏好对 | [Hugging Face](https://huggingface.co/datasets/wenbopan/Chinese-dpo-pairs) |
| DPO-En-Zh-20K | 中英文偏好数据 | [Hugging Face](https://huggingface.co/datasets/llamafactory/DPO-En-Zh-20k) |
| FuseChat 3.0 DPO | 通用偏好数据 | [Hugging Face](https://huggingface.co/datasets/FuseAI/FuseChat-3.0-DPO-Data) |
| MiniMind DPO/RLAIF | 偏好与强化学习数据 | [Hugging Face](https://huggingface.co/datasets/jingyaogong/minimind_dataset) |

## 9. 事件与场景素材

| 数据集 | 内容 | 来源 |
|---|---|---|
| CNewSum | 中文新闻与摘要 | [Website](https://dqwang122.github.io/projects/CNewSum/) |
| THUCNews | 中文新闻 | [Hugging Face](https://huggingface.co/datasets/Tongjilibo/THUCNews) |
| TNEWS | 中文新闻短文本 | [Hugging Face](https://huggingface.co/datasets/clue/clue) |

## 10. 诗歌、韵律与押韵

| 数据集 / 工具 | 内容 | 来源 |
|---|---|---|
| Chinese Poetry | 中文古典诗词 | [GitHub](https://github.com/chinese-poetry/chinese-poetry) |
| Poetry Collection | 中文诗歌集合 | [GitHub](https://github.com/open-chinese/poetry-collection) |
| ChinesePoetryLibrary | 中文古诗文 | [Hugging Face](https://huggingface.co/datasets/byj233/ChinesePoetryLibrary) |
| Couplet Dataset | 中文对联 | [GitHub](https://github.com/wb14123/couplet-dataset) |
| Pinyin Data | 汉字拼音词典 | [GitHub](https://github.com/mozillazg/pinyin-data) |
| Phrase Pinyin Data | 词语拼音词典 | [GitHub](https://github.com/mozillazg/phrase-pinyin-data) |
| PyPinyin | 拼音转换 | [GitHub](https://github.com/mozillazg/python-pinyin) |
| Chinese Rhyme Finder | 中文押韵检索 | [GitHub](https://github.com/QianyangPeng/chinese-rhyme-finder) |

## 11. 安全与辅助评测

| 数据集 | 内容 | 来源 |
|---|---|---|
| COLD | 中文冒犯性语言检测 | [GitHub](https://github.com/thu-coai/COLDataset) |
| ToxiCN | 中文毒性语言检测 | [GitHub](https://github.com/DUT-lujunyu/ToxiCN) |
| ToxiCN-MM | 中文有害梗图 | [Hugging Face](https://huggingface.co/datasets/JunyuLu/ToxiCN_MM) |
| PCR-ToxiCN | 中文谐音冒犯性文本 | [GitHub](https://github.com/HTG13503/PCR-ToxiCN) |

## 12. 数据资源索引

- [Hugging Face Datasets](https://huggingface.co/datasets)
- [ModelScope Datasets](https://modelscope.cn/datasets)
- [Awesome NLP Chinese Corpus](https://github.com/wangmuy/awesome-nlp-chinese-corpus)
- [ChineseNLPCorpus](https://github.com/InsaneLife/ChineseNLPCorpus)
- [NLCorpora](https://github.com/Lafitte1573/NLCorpora)
- [Awesome Instruction Datasets](https://github.com/jianzhnie/awesome-instruction-datasets)
- [Chinese Instruction Datasets](https://github.com/xv44586/Chinese-instruction-datasets)
- [LLMDataHub](https://github.com/Zjh-819/LLMDataHub)
- [Magpie-Align](https://huggingface.co/Magpie-Align)
- [OpenCSG](https://huggingface.co/opencsg)

---

注：以上均为候选资源，按需获取。使用前核查数据授权、下载可用性、语料质量及数据重叠；评测集与训练集保持独立。
