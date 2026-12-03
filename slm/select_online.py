"""Screen original network humor on the local GPU using binary answer scores."""
import argparse
import csv
import json
import random
import re
import time
from pathlib import Path

from .prepare_online import clean_post, weak_forum_rows, write_rows
from .prepare_round4 import records
from .protocol import normalized


CRITERIA = (
    '你是幽默短诗语料的质检员。原文必须同时满足两个条件才可通过。'
    '第一，给没看过视频和评论的人也能独立读懂。第二，原文本身有明确的反转、双关、自嘲或意外类比。'
    '如果只是在表达态度、普通提问、讲普通生活、讨论游戏或夸视频，即使非常口语化也拒绝。'
    '有低俗内容、纯人身攻击或缺少收尾也拒绝。只按示例输出标签。'
)
EXAMPLES = (
    ('明天上午八点上班，请大家记得打卡。', '拒绝'),
    ('我们部门效率特别高。周一刚开完提高效率的会，周二立刻就安排了复盘会。', '通过'),
    ('和视频里一样的款式，点头像进店，今天两件包邮。', '拒绝'),
    ('我终于弄懂工资为什么叫月薪了。发下来之后，我得等下个月才能再看见它。', '通过'),
    ('笑死，从三分二十开始我反复看了三遍，这个博主还是一如既往的有活。', '拒绝'),
    ('我妈问我擅长哪门外语。我说英语不行，但外卖小哥一打电话我就会说：马上下来。', '通过'),
    ('这把阵容前期真不行，等辅助出完第二件装备才算有点机会。', '拒绝'),
    ('我问老板能不能弹性上班，他说可以。后来发现是早上卡得很准，晚上可以一直往后弹。', '通过'),
    ('我昨天也收到过那条消息，结果是对方发错人了。我回家之后同事又和我确认了一下。', '拒绝'),
)
CHATTER = re.compile(r'[@＠]|打卡|求链接|求出处|指路|考古来了|点赞关注|前来报到|空耳字幕|'
                     r'第[一二三四五六七八九十0-9]+刷|第[一二三四五六七八九十0-9]+弹幕|'
                     r'(?:视频|课)里[的面]|几分几秒|这[一那]段|片尾曲|好听|捉虫|标题党|起猛了')


def bili_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for index, row in enumerate(csv.DictReader(stream), 1):
            text = row['message'].strip()
            if not 20 <= len(text) <= 230 or CHATTER.search(text):
                continue
            text = clean_post(text, minimum=18)
            if text:
                yield {'source': 'bilibili', 'source_id': f'bilibili/{index}', 'text': text}


def ccl_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['label'] != '5':
                continue
            text = clean_post(row['joke'])
            if text:
                yield {'source': 'ccl', 'source_id': f"ccl/{row['id']}", 'text': text}


def sample_bili(path, count, seed=42):
    rng = random.Random(seed)
    sample = []
    for i, row in enumerate(bili_rows(path)):
        if len(sample) < count:
            sample.append(row)
            continue
        slot = rng.randrange(i + 1)
        if slot < count:
            sample[slot] = row
    rng.shuffle(sample)
    seen = set()
    for row in sample:
        key = normalized(row['text'])
        if key not in seen:
            seen.add(key)
            yield row


def unique_threads(path):
    seen = set()
    for kind, ident, raw_text in weak_forum_rows(path, 2):
        title, sep, detail = raw_text.partition('\n')
        if sep:
            detail_key = normalized(detail)
            if not detail_key:
                raw_text = title
            elif detail_key.startswith(normalized(title)):
                raw_text = detail
        text = clean_post(raw_text)
        if text and ident not in seen:
            seen.add(ident)
            yield {'source': kind, 'source_id': f'{kind}/{ident}', 'text': text}


def make_candidates(args):
    path = Path(args.output)
    path.mkdir(parents=True, exist_ok=True)
    write_rows(path/'bilibili.jsonl', sample_bili(args.bili, args.bili_limit, args.seed))
    write_rows(path/'ccl.jsonl', ccl_rows(args.ccl))
    write_rows(path/'cfun.jsonl', (
        {k: row[k] for k in ('source', 'source_id', 'text')}
        for row in records(args.train) if row['category'] == 'online' and row['source'] == 'cfun'
    ))
    write_rows(path/'ruozhiba.jsonl', unique_threads(args.ruozhiba))


def answer_hidden(model, tokenizer, prompts, prefix_ids, prefix_cache):
    import torch
    from transformers.cache_utils import Cache, DynamicLayer

    class PrefixLayer(DynamicLayer):
        def __init__(self, layer, count):
            super().__init__()
            self.keys = layer.keys.expand(count, -1, -1, -1)
            self.values = layer.values.expand(count, -1, -1, -1)
            self.is_initialized = True

        def update(self, key_states, value_states, *args, **kwargs):
            return (torch.cat((self.keys, key_states), dim=-2),
                    torch.cat((self.values, value_states), dim=-2))

    ids = tokenizer(prompts, add_special_tokens=False)['input_ids']
    width = len(prefix_ids)
    if any(row[:width] != prefix_ids for row in ids):
        raise ValueError('Chat prefix tokens differ across scoring inputs')
    batch = tokenizer.pad({'input_ids': [row[width:] for row in ids]}, padding=True,
                          return_tensors='pt').to(next(model.parameters()).device)
    mask = batch.attention_mask
    positions = (mask.cumsum(-1) - 1).clamp_min(0) + width
    cache = Cache(layers=[PrefixLayer(layer, len(ids)) for layer in prefix_cache.layers])
    mask = torch.cat((mask.new_ones((len(ids), width)), mask), dim=1)
    return model.model(input_ids=batch.input_ids, attention_mask=mask, position_ids=positions,
                       past_key_values=cache, use_cache=False).last_hidden_state[:, -1]


def review_messages(text):
    messages = [{'role': 'system', 'content': CRITERIA}]
    for example, label in EXAMPLES:
        messages.extend(({'role': 'user', 'content': f'待审原文：\n{example}\n质检标签？'},
                         {'role': 'assistant', 'content': label}))
    messages.append({'role': 'user', 'content': f'待审原文：\n{text}\n质检标签？'})
    return messages


def bounded_batches(examples, batch_size):
    batch = []
    for example in examples:
        padded_chars = (len(batch) + 1) * len(example['text'])
        if batch and (len(batch) == batch_size or padded_chars > 6500):
            yield batch
            batch = []
        batch.append(example)
    if batch:
        yield batch


def score(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils.logging import disable_progress_bar

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Selector needs the local BF16 CUDA device')
    disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa',
    ).eval().to('cuda')
    options = [tokenizer.encode(option, add_special_tokens=False) for option in ('通过', '拒绝')]
    if any(len(option) != 1 for option in options):
        raise ValueError('Expected single-token label continuations')
    weights = model.get_output_embeddings().weight[[option[0] for option in options]].float()
    source = list(records(args.input))
    stop = len(source) if args.limit is None else min(len(source), args.offset + args.limit)
    inputs = source[args.offset:stop]
    if not inputs:
        raise ValueError('Empty selector batch')
    # Length buckets reduce padding without changing which examples enter the pilot.
    inputs.sort(key=lambda row: len(row['text']))
    started = time.monotonic()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_suffix('.part')
    with torch.inference_mode(), partial.open('x', encoding='utf-8', newline='\n') as stream:
        prefix = tokenizer.apply_chat_template(
            review_messages(''),
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ).rsplit('<|im_start|>user\n', 1)[0] + '<|im_start|>'
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        prefix_cache = model.model(input_ids=torch.tensor([prefix_ids], device='cuda'),
                                   use_cache=True).past_key_values
        scored = 0
        for index, batch in enumerate(bounded_batches(inputs, args.batch)):
            messages = [review_messages(row['text']) for row in batch]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
            hidden = answer_hidden(model, tokenizer, text, prefix_ids, prefix_cache)
            logits = hidden.float() @ weights.T
            probabilities = logits.softmax(-1)[:, 0].tolist()
            for row, probability in zip(batch, probabilities):
                stream.write(json.dumps({**row, 'selection_score': probability}, ensure_ascii=False)+'\n')
            scored += len(batch)
            if index % 50 == 0:
                stream.flush()
                print('scored', scored, 'of', len(inputs),
                      'seconds', round(time.monotonic()-started, 1), flush=True)
    partial.rename(output)
    print('Finished', len(inputs), 'seconds', round(time.monotonic()-started, 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    prep = actions.add_parser('candidates')
    for key in ('bili', 'ccl', 'train', 'ruozhiba', 'output'):
        prep.add_argument('--'+key, required=True)
    prep.add_argument('--bili-limit', type=int, default=150000)
    prep.add_argument('--seed', type=int, default=42)
    scoring = actions.add_parser('score')
    for key in ('model', 'input', 'output'):
        scoring.add_argument('--'+key, required=True)
    scoring.add_argument('--offset', type=int, default=0)
    scoring.add_argument('--limit', type=int)
    scoring.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()
    (make_candidates if args.action == 'candidates' else score)(args)


if __name__ == '__main__':
    main()
