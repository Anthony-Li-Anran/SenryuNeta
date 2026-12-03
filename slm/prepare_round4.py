"""Expand the training corpus while preserving every frozen evaluation file."""
import argparse
import json
import math
import random
import re
import shutil
import zipfile
from collections import Counter
from html import unescape
from pathlib import Path
from urllib.parse import urlsplit

from .packing import packed_blocks
from .prepare_retry import OverlapIndex
from .protocol import normalized, read_json, sha256, verify_manifest, write_json


C3 = 'FreedomIntelligence/crosstalk-generation'
KINDS = {'对口相声', '多口相声', '群口相声', '小品'}
ROLE = re.compile(r'^\s*[（(]?(?P<name>[\u3400-\u9fffA-Za-z0-9·]{1,10})[）)]?[；;]?[：:]\s*')
HAN = re.compile(r'[\u3400-\u9fff]')
CONTACT = re.compile(r'(?<!\d)1[3-9]\d{9}(?!\d)|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
WRAPPER = re.compile(r'^(?:转载自|文章来自|剧本来源|本文来源|责任编辑|编辑推荐|点击阅读|免责声明|相关推荐|本网站|联系我们|作者简介|小编[：:]|随机推荐|上传日期|QQ[：:]|主编[：:]|演员名单|表演者|PS[：:])', re.IGNORECASE)
NOT_ROLES = {'作者', '编剧', '导演', '来源', '人物', '角色', '演员', '时长', '时间', '地点',
             '场景', '布景', '介绍', '道具', '旁白', '简介', '说明', '摘要', '剧本', '主题', '背景',
             '提要', '话题', '主持词', '注意', '电话', '邮箱', '地址', '备注', '导演兼编剧',
             '参演人员', '故事梗概', '开场', '置景', '第一幕', '第二幕', '第三幕', '幕启', '结束语',
             '剧中人物', '主要人物', '人物介绍', '服装', '语言', '电话响', '上传日期', '小品'}
ADS = ('包邮', '联系客服', '立即购买', '加盟热线', '点击下载', '扫描二维码', '最低报价',
       '关注公众号', '优惠券', '授课机构', '报名咨询', '厂家直销', '楼盘详情', '考前押题')
WEB_NOISE = ('直播吧', '责任编辑', '点击查看', '阿里巴巴', '京东价', '小编推荐', '中新网', '上一页',
             '原文链接', '下一篇', '温馨提示', '百度网盘', '本专业', '本学位点', '致力于提供', '设备供应',
             '培训班', '考试辅导', '高校招生', '厂家', '销售电话', '服务热线', '有限公司', '本公司',
             '官方网站', '论坛官方公众号', '移民顾问', '行业领先', '治疗方案', '医嘱和处方', '经典方剂',
             '制药公司', 'FDA加速批准', '此条目需要', '更新日期', '点击下方', '前景广阔', '产品特色')
BAD_DIALOGUE = re.compile(r'https?://|www\.|加我|找我私聊|关注我|有偿|收徒|卖号|转发微博|为您反馈|记录反馈|相关部门|您的需求|订单编号|人工客服')
SERIOUS_STAGE = re.compile(r'廉正|廉政|反腐|法治小品|安全教育|安全生产|煤矿安全|消防部队|军民情|教师节|护士节|抗震|救灾|征兵|供水人|先进事迹|团圆献礼|感恩教育|喜迎|精神文明|产品推介|营销|宣传教育|职业道德|服务之星|工作总结')
HUMOR_SIGNAL = re.compile(r'搞笑|喜剧|爆笑|幽默|恶搞|小沈阳|潘长江|宋小宝|宋丹丹|赵本山|陈佩斯|朱时茂|郭冬临|冯巩|蔡明|沈腾|贾玲|巩汉林|郝建|逗乐|包袱|谐音|滑稽|笑场|哄堂大笑|笑声|大笑|笑着|观众笑|哈哈|哎呦|哎哟|嗐')
SERIOUS_ENDING = re.compile(r'社会的和谐|建设和谐社会|精神文明|改革开放的伟大|开创美好的未来|爱岗敬业|民族复兴|祖国的明天|服务至上做贡献|接续奋斗|向各位领导|不忘初心|提高安全意识|中华民族的伟大|加强廉政|与时俱进')
TRAINER_PROVENANCE = 'openbmb/Ultra-FineWeb (SkyPile)'


def records(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def family(row):
    url = urlsplit(row.get('origin_url') or '')
    title = normalized(row.get('origin_title') or '')
    return {key for key in (('title', title), ('url', url.netloc.lower() + url.path.rstrip('/')),
                            ('group', row.get('group_id') or '')) if key[1]}


def dialogue_text(text):
    return normalized('\n'.join(ROLE.sub('', line, count=1) for line in text.splitlines()))


class Guard:
    def __init__(self, threshold, width):
        self.index = OverlapIndex(threshold)
        self.width = width
        self.substrings = set()
        self.families = set()
        self.additional_holdout = None

    def add_holdout(self, text, keys=()):
        self.families.update(keys)
        canonical = dialogue_text(text)
        self.index.add(canonical, reference=True)
        self.substrings.update(canonical[i:i+self.width]
                               for i in range(len(canonical)-self.width+1))

    def holdout_reason(self, canonical, keys):
        if self.families.intersection(keys):
            return 'family'
        if any(canonical[i:i+self.width] in self.substrings
               for i in range(len(canonical)-self.width+1)):
            return 'heldout_substring'
        return None

    def claim(self, text, keys):
        canonical = dialogue_text(text)
        if self.additional_holdout is not None:
            other = self.additional_holdout
            if other.holdout_reason(canonical, keys) or other.index.contains(canonical):
                return 'short_holdout_overlap'
        reason = self.holdout_reason(canonical, keys)
        if reason:
            return reason
        if not self.index.add(canonical):
            return 'text_overlap'
        self.families.update(keys)
        return None


def normalize_line(line):
    line = unescape(line.replace('<\\/p>', '').replace('</p>', '').replace('<p>', ''))
    return re.sub(r'[ \t\u3000]+', ' ', line).strip()


def clean_stage(text):
    if '\ufffd' in text or '\x00' in text or '<|' in text or CONTACT.search(text):
        return None
    lines = [normalize_line(line) for line in text.splitlines()]
    lines = [line for line in lines if line and not WRAPPER.match(line)]
    tagged = []
    for i, line in enumerate(lines):
        match = ROLE.match(line)
        if (match and match['name'] not in NOT_ROLES and '分别扮演' not in match['name']
                and not match['name'].endswith(('舞台外', '桌旁', '接电话', '饭桌'))
                and HAN.search(line[match.end():])
                and not any(term in line for term in ADS)):
            tagged.append((i, match['name'], match.group(), line[match.end():]))
    if len(tagged) < 8 or len({name for _, name, _, _ in tagged}) < 2:
        return None
    if tagged[-1][0] < len(lines) - 7 or sum(len(lines[i]) for i, *_ in tagged) < .58*sum(map(len, lines)):
        return None
    # A long run of unlabelled prose can be a transcript gap or a second story.
    if any(right[0]-left[0] > 5 for left, right in zip(tagged, tagged[1:])):
        return None
    retained = []
    for k, (i, name, _, speech) in enumerate(tagged):
        if k:
            retained.extend(line for line in lines[tagged[k-1][0]+1:i]
                            if line.startswith(('（', '(')) and line.endswith(('）', ')')) and len(line)<=90)
        retained.append(f'{name}:{speech}')
    result = '\n'.join(retained)
    if not 200 <= len(result) <= 50000:
        return None
    return result, len(tagged)


def clean_dialogue(value):
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value) or not 4 <= len(value) <= 12:
        return None
    turns = [re.sub(r'\s+', '', x).strip() for x in value]
    if any(not turn or '\ufffd' in turn or '<|' in turn or not HAN.search(turn) for turn in turns):
        return None
    text = '\n'.join(turns)
    if not 36 <= len(normalized(text)) <= 320 or len({normalized(x) for x in turns}) < 4:
        return None
    if CONTACT.search(text) or BAD_DIALOGUE.search(text) or any(term in text for term in ADS):
        return None
    bigrams = [set(re.findall(r'(?=([\u3400-\u9fff]{2}))', turn)) for turn in turns]
    if (len(HAN.findall(text)) < .55*len(text) or sum(len(turn)>=7 for turn in turns)<2
            or not any(a & b for a,b in zip(bigrams,bigrams[1:]))):
        return None
    return text


def clean_web(row):
    text = row.get('text')
    if row.get('source') != 'SkyPile' or not isinstance(text, str) or '\ufffd' in text or '<|' in text:
        return None
    lines = [normalize_line(line) for line in text.splitlines()]
    keep = [line for line in lines if line and not WRAPPER.match(line)]
    text = '\n'.join(keep)
    if not 350 <= len(text) <= 4500 or CONTACT.search(text) or any(term in text for term in (*ADS, *WEB_NOISE)):
        return None
    if (len(HAN.findall(text)) < .62*len(text) or not re.search(r'[。！？]$', text)
            or len(re.findall(r'[。！？]', text)) < 6 or len(set(keep)) < .9*len(keep)
            or re.search(r'<[/\\a-zA-Z]|https?://|[|]{2,}', text)):
        return None
    return text


def old_references(root, data, guards, c3_root):
    guard, previous = guards
    for batch in read_json(data/'benchmarks.json').values():
        for question in batch:
            guard.add_holdout(question['text'])
    for folder in ('midtrain', 'midtrain_retry'):
        for split in ('domain_val', 'domain_test', 'general_val', 'general_test'):
            for item in records(root/folder/(split+'.jsonl')):
                guard.add_holdout(item['text'], family(item))
    with zipfile.ZipFile(c3_root/'dev_raw.zip') as z:
        for name in sorted(n for n in z.namelist() if n.endswith('.txt')):
            text = z.read(name).decode('utf-8', errors='replace')
            meta = json.loads(z.read(name[:-4]+'.cfg'))
            keys = family({'origin_title': meta.get('title'), 'origin_url': meta.get('source')})
            guard.add_holdout(text, keys)
    test = (c3_root/'test_filter_50x20.txt').read_text(encoding='utf-8-sig')
    for part in re.split(r'\n\s*\n', test):
        if part.strip():
            guard.add_holdout(part)
    for row in records(data/'train.jsonl'):
        if row['category'] == 'crosstalk':
            previous.families.update(family(row))
            previous.index.add(dialogue_text(row['text']), reference=True)


def stage_pool(path, tokenizer, eos, guards, config, rejected):
    guard, previous = guards
    length = config['sequence_length']
    pool = []
    with zipfile.ZipFile(path) as z:
        metadata = json.loads(z.read('cleanExportData/meta.json'))
        for meta in metadata:
            if meta['type'] not in KINDS or not meta.get('source'):
                continue
            try:
                text = z.read('cleanExportData/'+meta['filePath']).decode('utf-8')
            except (UnicodeError, KeyError):
                rejected['stage_decode'] += 1
                continue
            clean = clean_stage(text)
            if not clean:
                rejected['stage_structure'] += 1
                continue
            text, turns = clean
            title = unescape(meta.get('title') or '')
            if (SERIOUS_STAGE.search(title) or SERIOUS_ENDING.search(text[-650:])
                    or (meta['type'] == '小品' and not HUMOR_SIGNAL.search(title+'\n'+text))):
                rejected['stage_genre'] += 1
                continue
            ident = f"c3/{meta['idx']}"
            url = meta['source']
            row = {'source': C3, 'category': 'stage', 'source_id': ident, 'group_id': ident,
                   'origin_url': url, 'origin_title': title, 'genre': meta['type'],
                   'origin_file': meta['filePath'], 'archive_sha256': config['c3_archive_sha256'],
                   'turns': turns, 'text': text}
            keys = family(row)
            overlap = guard.claim(text, keys)
            if overlap:
                rejected[f'stage_{overlap}'] += 1
                continue
            row['new_stage'] = not (keys & previous.families or previous.index.contains(dialogue_text(text)))
            row['ids'] = encode(tokenizer, eos, text)
            row['align_tail'] = len(row['ids']) >= length
            pool.append(row)
    return pool


def encode(tokenizer, eos, text):
    return tokenizer.encode(text, add_special_tokens=False).ids + [eos]


def support_pool(path, category, tokenizer, eos, guard, limit, seed, digest, rejected, sample_rate=.55, cleaner=None):
    rng = random.Random(seed)
    source_name = 'LCCC' if category == 'dialogue' else TRAINER_PROVENANCE
    if cleaner is None:
        cleaner = (lambda row: clean_dialogue(row.get('text'))) if category == 'dialogue' else clean_web
    good, tokens = [], 0
    for number, row in enumerate(records(path)):
        # Spread short conversations over the source instead of taking a contiguous prefix.
        if category == 'dialogue' and rng.random() > sample_rate:
            continue
        text = cleaner(row)
        if not text:
            rejected[f'{category}_structure'] += 1
            continue
        ident = f'{category}/{number}'
        reason = guard.claim(text, {('group', ident)})
        if reason:
            rejected[f'{category}_{reason}'] += 1
            continue
        ids = encode(tokenizer, eos, text)
        good.append({'source': source_name, 'category': category, 'source_id': ident,
                     'group_id': ident, 'input_line': number, 'input_sha256': digest,
                     'text': text, 'ids': ids})
        tokens += len(ids)
        if tokens >= limit:
            break
    return good


def take_budget(pool, limit):
    selected, used = [], 0
    for row in pool:
        n = len(row['ids'])
        if used+n <= limit:
            selected.append(row)
            used += n
    return selected


def size(rows):
    return sum(len(row['ids']) for row in rows)


def sample_review(selected, seed):
    rng = random.Random(seed)
    long_pool = [r for r in selected['stage'] if r['new_stage'] and r['align_tail']]
    first = rng.sample(long_pool, 50)
    found = {r['source_id'] for r in first}
    remaining = [r for r in selected['stage'] if r['new_stage'] and r['source_id'] not in found]
    samples = first + rng.sample(remaining, 50)
    samples += rng.sample(selected['dialogue'], 50) + rng.sample(selected['general'], 50)
    return [{k: r[k] for k in ('source_id','category','text','new_stage','align_tail','genre','origin_title') if k in r}
            for r in samples]


def prepare(args):
    from tokenizers import Tokenizer

    cfg = read_json(args.config)
    root, out = Path(args.processed), Path(args.output)
    data = root/'midtrain_round3'
    original = verify_manifest(data)
    if sha256(data/'manifest.json') != cfg['round3_manifest_sha256']:
        raise ValueError('Frozen evaluation package differs from round 3')
    for key in ('domain_improvement','domain_ci_minimum','general_degradation','require_general_ci',
                'benchmark_drop','bootstrap_repetitions','model','revision','sequence_length'):
        if cfg[key] != original['config'][key]:
            raise ValueError(f'Fixed evaluation condition changed: {key}')
    if out.exists():
        raise FileExistsError(out)
    source = Path(args.c3)
    for name, key in (('CompleteMetaExportData.zip','c3_archive_sha256'),
                      ('dev_raw.zip','c3_dev_sha256'),('test_filter_50x20.txt','c3_test_sha256')):
        if sha256(source/name) != cfg[key]:
            raise ValueError(f'Source hash mismatch: {name}')
    tokenizer = Tokenizer.from_file(str(Path(args.tokenizer)/'tokenizer.json'))
    eos = tokenizer.token_to_id('<|endoftext|>')
    if eos != 151643:
        raise ValueError('Unexpected Qwen EOS token')
    guards = [Guard(cfg['near_duplicate_threshold'], cfg['heldout_substring_chars']) for _ in range(2)]
    old_references(root, data, guards, source)
    rejected = Counter()
    try:
        stage = stage_pool(source/'CompleteMetaExportData.zip', tokenizer, eos, guards, cfg, rejected)
        rng = random.Random(cfg['seed'])
        rng.shuffle(stage)
        old = [r for r in stage if not r['new_stage']]
        fresh = [r for r in stage if r['new_stage']]
        print('Stage pool', {'old_tokens': size(old), 'fresh_tokens': size(fresh),
              'fresh_long_tokens': size(r for r in fresh if r['align_tail']), 'docs': len(stage)}, flush=True)
        old.sort(key=lambda row: not row['align_tail'])
        fresh.sort(key=lambda row: (not row['align_tail'], row['genre'] == '小品',
                                    not bool(HUMOR_SIGNAL.search(row['origin_title']))))
        stage = take_budget(old, 1050000) + fresh
        raw_sources = {kind: {'path': str(path), 'sha256': sha256(path)} for kind, path in
                       {'dialogue': Path(args.dialogue), 'general': Path(args.web)}.items()}
        for kind, info in raw_sources.items():
            if info['sha256'] != cfg[f'{kind}_sha256']:
                raise ValueError(f'Local source hash differs from fetch manifest: {kind}')
        pools = {'stage': stage}
        cap = min(cfg['max_tokens'], int(size(stage)/cfg['mix']['stage']))
        for kind in ('general','dialogue'):
            info = raw_sources[kind]
            pools[kind] = support_pool(info['path'], kind, tokenizer, eos, guards[0],
                math.ceil(cap*cfg['mix'][kind]*1.05), cfg['seed'], info['sha256'], rejected)
            print(kind, 'candidate tokens', size(pools[kind]), flush=True)
        cap = min(cap, *(int(size(pool)/cfg['mix'][kind]) for kind, pool in pools.items()))
        selected = {kind: take_budget(pool, math.floor(cap*cfg['mix'][kind])) for kind, pool in pools.items()}
        mix = {kind: size(pool) for kind, pool in selected.items()}
        train = [row for pool in selected.values() for row in pool]
        rng.shuffle(train)
        lengths = [len(block) for block in packed_blocks(train, cfg['sequence_length'])]
        tokens = sum(lengths)
        new = size(r for r in selected['stage'] if r['new_stage'])
        new_long = size(r for r in selected['stage'] if r['new_stage'] and r['align_tail'])
        print('Selected', {'mix': mix,'actual': tokens,'new': new,'new_long': new_long}, 'rejected', dict(rejected), flush=True)
        if (tokens < cfg['min_train_tokens'] or new < cfg['min_new_stage_tokens']
                or new_long < cfg['min_new_long_stage_tokens'] or tokens != sum(mix.values())):
            raise ValueError('Accepted corpus has insufficient new, long or total tokens')
        if any(abs(mix[k]/tokens-w) > cfg['mix_tolerance'] for k,w in cfg['mix'].items()):
            raise ValueError('Frozen token mix outside the approved tolerance')
        audit = sample_review(selected, cfg['review_seed'])
    finally:
        del guards
    out.mkdir(parents=True, exist_ok=False)
    for name in original['files']:
        if name not in ('train.jsonl', 'audit.json'):
            shutil.copyfile(data/name, out/name)
    for path, data_rows in ((out/'train.jsonl', train), (out/'review_samples.jsonl', audit)):
        with path.open('x',encoding='utf-8',newline='\n') as f:
            for row in data_rows:
                f.write(json.dumps(row, ensure_ascii=False)+'\n')
    write_json(out/'data_audit.json', {'sources': raw_sources, 'rejected': dict(rejected),
        'stage_archive': {'revision':cfg['c3_revision'],'sha256':cfg['c3_archive_sha256']},
        'new_stage_tokens':new, 'new_long_stage_tokens':new_long,
        'aligned_stage_endings':sum(bool(r.get('align_tail')) for r in train),
        'detected_heldout_overlap_in_selected':0,
        'dedup':'group, normalized title and source URL, exact normalized text, exact 5-gram Jaccard, exact held-out 128-character span'})
    hashes = {p.name:sha256(p) for p in out.iterdir()}
    write_json(out/'manifest.json', {**original, 'config':cfg, 'files':hashes,
        'round3_manifest_sha256':cfg['round3_manifest_sha256'], 'train_tokens':tokens,
        'mix_tokens':mix, 'split_counts':{**original['split_counts'], 'train':len(train)},
        'optimizer_steps':math.ceil(len(lengths)/cfg['accumulation_steps'])})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('processed','c3','dialogue','web','tokenizer','output'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--config',default='configs/midtrain_round4.json')
    prepare(p.parse_args())


if __name__=='__main__': main()
