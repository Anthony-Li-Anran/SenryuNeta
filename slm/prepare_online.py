"""Freeze the network-humor Mid-train corpus and its paired evaluation inputs."""
import argparse
import csv
import json
import math
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from .packing import packed_blocks
from .prepare_round4 import (
    ADS, CONTACT, HAN, SERIOUS_ENDING, SERIOUS_STAGE, Guard, clean_dialogue, clean_stage, clean_web,
    encode, family, old_references, records, size, support_pool, take_budget,
)
from .protocol import normalized, read_json, sha256, verify_manifest, write_json


CFUN_PROMPT = '我将给你笑话的第一句话，请你生成整个笑话。笑话的第一句话如下：'
SOURCE_FILES = {'cfun': 'CFunSet.json', 'ruozhiba': 'wisdomBar_raw.csv', 'chime': 'chime_mcq.json'}
THREAD = re.compile(r'^/p/(\d+)/?$')
POST_NOISE = re.compile(
    r'https?://|www\.|<\||\ufffd|\x00|\[图片\]|【图片】|[看发求上]图|如图|投票|吧务|水帖|删帖|刷经验|'
    r'蹲后续|私信我|有人在吗|求关注|求科普|求解答|求资源|加群|点击|转载自|楼主|沙发|顶帖|'
    r'他妈的|草泥马|操你|死全家|约炮|强奸|色情|生殖器|裸体|[傻煞狗牛][逼bB]|\b(?:tmd|nmsl|sb)\b', re.I
)
UNSUITABLE = re.compile(
    r'同父异母|乱伦|娶了她|性骚扰|呻吟|陪睡|做爱|嫖娼|失足女|避孕套|色情|捐\*|小\W*婊|'
    r'奶子|露胸|胸太大|胖妹|滚出来|操[你他]|去死吧|撕票|搞死你|戳瞎|舔人家|基佬|'
    r'吧友|病友|弱智主|弱智吧|全院|持续连载|修订版|蹲一个|在线等|求个|没图|图床|'
    r'听不懂这个梗|麻烦各位|求助帖|搬运帖|回复可见|引用楼层|又来水帖', re.I
)
DIALOGUE_NOISE = re.compile(r'拉黑|关键信息.*打码|配不上|地图炮|不要脸|死爹|配方减肥|饿[了肚]三天|'
                            r'剧透|你有病|吵什么|营销号|转给|求互关|给个关注|原帖|楼[主人层]|脑残')
WEB_BOILERPLATE = re.compile(r'保留所有权利|本站内容|如有侵权|特别授权|本页面最后修改|本文摘要|免责声明|'
                             r'报名|注册商标|合作伙伴|微信扫码|接受预定|质量保证|尺寸规格|产品型号|'
                             r'药品说明书|服药|药品通用名|建议咨询|副作用|处方药|临床用药|医院挂号|'
                             r'博士后招聘|招聘岗位|研究计划及其他|小程序|此处下载|下载链接|来源[:：]|'
                             r'编辑[:：]|客座总编辑|图[一二三四0-9][:：]|阅读全文|制备工艺|欢迎咨询')
STAGE_TITLE_NOISE = re.compile(r'公司年会|年会相声|主题相声|宣讲|领导|知识宣传|党史|安全用卡|企业文化|'
                               r'安全生产|节日献礼|税务|新冠肺炎|防疫知识|补贴的钱')
CHIME_LABELS = (' A', ' B', ' C', ' D', ' E')


def clean_post(text, minimum=14):
    if POST_NOISE.search(text) or UNSUITABLE.search(text) or CONTACT.search(text) or any(term in text for term in ADS):
        return None
    text = '\n'.join(line.strip() for line in text.splitlines() if line.strip())
    han = ''.join(HAN.findall(text))
    if not minimum <= len(han) <= 1000 or len(han) < .55 * len(text):
        return None
    if len(set(han)) < 8 or re.search(r'([\u3400-\u9fffA-Za-z0-9])\1{4,}', text):
        return None
    return text


def original_joke(row):
    beginning, end = row['input'].strip(), row['output'].strip()
    if len(HAN.findall(end)) < 8 or not beginning:
        return None
    return end if normalized(end).startswith(normalized(beginning)) else beginning + end


def online_dialogue(row):
    text = clean_dialogue(row.get('text'))
    if not text or DIALOGUE_NOISE.search(text) or UNSUITABLE.search(text):
        return None
    turns = text.splitlines()
    if (len(normalized(turns[0])) < 5 or len(normalized(turns[-1])) < 2
            or max(map(len, turns)) > 130):
        return None
    return text


def online_web(row):
    text = clean_web(row)
    if not text or WEB_BOILERPLATE.search(text):
        return None
    if text[:1] in '，；、：' or re.match(r'^\d+\s*[、.．)）]', text):
        return None
    return text


def online_rows(raw, minimum_replies):
    for i, row in enumerate(read_json(raw/SOURCE_FILES['cfun'])):
        if row['instruction'] == CFUN_PROMPT:
            text = original_joke(row)
            if text:
                yield 'cfun', i, text
    yield from weak_forum_rows(raw/SOURCE_FILES['ruozhiba'], minimum_replies)


def weak_forum_rows(path, minimum_replies):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            match = THREAD.fullmatch(urlsplit(row['href']).path)
            if match and row['num_reply'].isdigit() and int(row['num_reply']) >= minimum_replies:
                title, detail = row['title'].strip(), row['detail'].strip()
                if detail and normalized(detail) != normalized(title):
                    title += '\n' + detail
                yield 'ruozhiba', match[1], title


def chime_questions(path, guard, rng, count):
    questions = []
    for i, row in enumerate(read_json(path)):
        options = [row['options'][str(j)] for j in range(1, 6)]
        gold = int(row['correct_answer']) - 1
        sentence = row['sentence'].strip()
        blank = re.search(r'_{2,}', sentence)
        if blank is None or not 0 <= gold < len(options):
            raise ValueError(f'Invalid CHIME question {i}')
        filled = sentence[:blank.start()] + options[gold] + sentence[blank.end():]
        guard.add_holdout(filled)
        for context in (sentence[:blank.start()], sentence[blank.end():]):
            if len(normalized(context)) >= guard.width:
                guard.add_holdout(context)
        prompt = ('选择最符合语境的网络用语。\n句子：' + sentence + '\n'
                  + '\n'.join(f'{label.strip()}. {option}' for label, option in zip(CHIME_LABELS, options))
                  + '\n答案：')
        questions.append({'id': f'chime/{i}', 'text': filled, 'prompt': prompt,
                          'choices': list(CHIME_LABELS), 'gold': gold, 'subject': 'meme'})
    return rng.sample(questions, count)


def online_splits(raw, cfg, tokenizer, eos, guard, short, rejected):
    rng = random.Random(cfg['seed'])
    pool = {'cfun': [], 'ruozhiba': []}
    for source, key, raw_text in online_rows(raw, cfg['minimum_thread_replies']):
        text = clean_post(raw_text)
        if text:
            ident = f'{source}/{key}'
            pool[source].append({'source': source, 'category': 'online', 'source_id': ident,
                                 'group_id': ident, 'source_stratum': source, 'text': text})
        else:
            rejected[f'{source}_structure'] += 1

    splits = {'domain_val': [], 'domain_test': [], 'train': []}
    # Freeze holdouts first so shortened reposts cannot enter any training source.
    for source, candidates in pool.items():
        rng.shuffle(candidates)
        remaining = iter(candidates)
        for split, target in cfg['online_documents_per_source'].items():
            chosen = 0
            for row in remaining:
                if guard.claim(row['text'], family(row)):
                    rejected[f'{source}_holdout_overlap'] += 1
                    continue
                short.add_holdout(row['text'], family(row))
                row['ids'] = encode(tokenizer, eos, row['text'])
                splits[split].append(row)
                chosen += 1
                if chosen == target:
                    break
            if chosen != target:
                raise ValueError(f'{source} lacks eligible {split} documents')
        splits['train'].extend(remaining)

    rng.shuffle(splits['train'])
    train = []
    for row in splits['train']:
        source = row['source']
        failure = guard.claim(row['text'], family(row))
        if failure:
            rejected[f'{source}_{failure}'] += 1
            continue
        row['ids'] = encode(tokenizer, eos, row['text'])
        train.append(row)
    splits['train'] = train
    return splits


def prior_stage(path, guard, tokenizer, eos, length):
    for row in records(path):
        title = row.get('origin_title') or ''
        if row['category'] != 'crosstalk' or SERIOUS_STAGE.search(title) or STAGE_TITLE_NOISE.search(title):
            continue
        clean = clean_stage(row['text'])
        if not clean or SERIOUS_ENDING.search(clean[0][-650:]) or clean[0].endswith(('――', '——', '说：')):
            continue
        text, _ = clean
        if guard.claim(text, family(row)):
            continue
        ids = encode(tokenizer, eos, text)
        yield {**row, 'category': 'stage', 'text': text, 'ids': ids, 'align_tail': len(ids) >= length}


def audit_samples(selected, cfg):
    by_group = {name: [] for name in cfg['data_review_groups']}
    for category, rows in selected.items():
        for row in rows:
            group = row['source'] if category == 'online' else category
            by_group[group].append(row)
    rng = random.Random(cfg['review_seed'])
    for group, count in cfg['data_review_groups'].items():
        for row in rng.sample(by_group[group], count):
            yield {'review_group': group, 'source_id': row['source_id'], 'text': row['text'],
                   **{k: row[k] for k in ('origin_title',) if k in row}}


def write_rows(path, values):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        for row in values:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def prepare(args):
    from tokenizers import Tokenizer

    cfg = read_json(args.config)
    root, raw, out = map(Path, (args.processed, args.raw, args.output))
    if out.exists():
        raise FileExistsError(out)
    base = root/'midtrain_round3'
    original = verify_manifest(base)
    if sha256(base/'manifest.json') != cfg['round3_manifest_sha256']:
        raise ValueError('Round 3 frozen comparison package differs')
    if read_json(raw/'revisions.json') != cfg['online_revisions']:
        raise ValueError('Online source revisions differ from the fixed protocol')
    for name, filename in SOURCE_FILES.items():
        if sha256(raw/filename) != cfg['online_source_sha256'][name]:
            raise ValueError(f'Online source checksum differs: {name}')
    sources = {'dialogue': Path(args.dialogue), 'general': Path(args.web)}
    for name, path in {**sources, 'c3_dev': Path(args.c3)/'dev_raw.zip',
                       'c3_test': Path(args.c3)/'test_filter_50x20.txt'}.items():
        if sha256(path) != cfg[f'{name}_sha256']:
            raise ValueError(f'Existing source checksum differs: {name}')
    tokenizer = Tokenizer.from_file(str(Path(args.tokenizer)/'tokenizer.json'))
    eos = tokenizer.token_to_id('<|endoftext|>')
    if eos != 151643:
        raise ValueError('Unexpected Qwen EOS token')
    main_guard = Guard(cfg['near_duplicate_threshold'], cfg['heldout_substring_chars'])
    short = Guard(cfg['near_duplicate_threshold'], cfg['online_heldout_substring_chars'])
    main_guard.additional_holdout = short
    old_references(root, base, (main_guard, Guard(cfg['near_duplicate_threshold'], 128)), Path(args.c3))
    rng = random.Random(cfg['seed'])
    chime = chime_questions(raw/SOURCE_FILES['chime'], short, rng, cfg['chime_questions'])
    rejected = Counter()
    split = online_splits(raw, cfg, tokenizer, eos, main_guard, short, rejected)
    online = split.pop('train')
    print('Network humor candidates', {k: size(r for r in online if r['source'] == k)
          for k in ('cfun', 'ruozhiba')}, flush=True)
    pools = {'online': online, 'stage': list(prior_stage(base/'train.jsonl', main_guard, tokenizer,
                                                        eos, cfg['sequence_length']))}
    cap = min(cfg['max_tokens'], *(int(size(pools[k])/cfg['mix'][k]) for k in pools))
    for category, path in sources.items():
        pools[category] = support_pool(path, category, tokenizer, eos, main_guard,
            math.ceil(cap * cfg['mix'][category] * 1.03), cfg['seed'], cfg[f'{category}_sha256'], rejected,
            sample_rate=1., cleaner=online_dialogue if category == 'dialogue' else online_web)
    capacity = {k: size(v) for k, v in pools.items()}
    cap = min(cap, *(int(capacity[k]/w) for k, w in cfg['mix'].items()))
    selected = {k: take_budget(pools[k], math.floor(cap*w)) for k, w in cfg['mix'].items()}
    mix = {k: size(pool) for k, pool in selected.items()}
    print('Capacity', capacity, 'Selected', mix, 'Rejected', dict(rejected), flush=True)
    if sum(mix.values()) < cfg['min_train_tokens']:
        raise ValueError('Insufficient unique tokens at the approved proportions')
    samples = list(audit_samples(selected, cfg))
    train = [row for pool in selected.values() for row in pool]
    rng.shuffle(train)
    lengths = [len(block) for block in packed_blocks(train, cfg['sequence_length'])]
    tokens = sum(lengths)
    if tokens != sum(mix.values()) or any(abs(mix[k]/tokens-w) > cfg['mix_tolerance']
                                          for k, w in cfg['mix'].items()):
        raise ValueError('Packed corpus differs from the approved token proportions')
    out.mkdir(parents=True, exist_ok=False)
    for name in ('general_val', 'general_test'):
        shutil.copyfile(base/(name+'.jsonl'), out/(name+'.jsonl'))
    shutil.copyfile(base/'domain_test.jsonl', out/'stage_test.jsonl')
    for name, values in {**split, 'train': train, 'review_samples': samples}.items():
        write_rows(out/(name+'.jsonl'), values)
    write_json(out/'benchmarks.json', {**read_json(base/'benchmarks.json'), 'chime': chime})
    write_json(out/'data_audit.json', {'candidate_tokens': capacity, 'rejected': dict(rejected),
        'selected_online_tokens': {k: size(r for r in selected['online'] if r['source'] == k)
                                   for k in ('cfun','ruozhiba')},
        'sources': cfg['online_revisions'], 'source_hashes': cfg['online_source_sha256'],
        'dedup': 'thread ID, normalized text, exact character 5-gram Jaccard, and protected snippets'})
    write_json(out/'manifest.json', {'config': cfg, 'files': {p.name: sha256(p) for p in out.iterdir()},
        'train_tokens': tokens, 'mix_tokens': mix,
        'optimizer_steps': math.ceil(len(lengths)/cfg['accumulation_steps']),
        'evaluation_input_tokens': {'stage_test': original['evaluation_input_tokens']['domain_test'],
                                    **{k: original['evaluation_input_tokens'][k]
                                     for k in ('general_val', 'general_test')},
                                    **{k: size(v) for k, v in split.items()}},
        'split_counts': {'train': len(train), **{k: len(v) for k, v in split.items()},
                         **{k: original['split_counts'][k] for k in ('general_val','general_test')},
                         'stage_test': original['split_counts']['domain_test']}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('processed', 'raw', 'c3', 'dialogue', 'web', 'tokenizer', 'output'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--config', default='configs/midtrain_online.json')
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
