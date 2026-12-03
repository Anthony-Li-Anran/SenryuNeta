"""Prepare a smaller online-humor Mid-train corpus for independent review."""
import argparse
import csv
import json
import zipfile
import math
import random
import re
from collections import Counter
from itertools import chain
from pathlib import Path
from shutil import copyfile

from .packing import packed_blocks
from .prepare_online import audit_samples, chime_questions, online_dialogue, online_web, write_rows
from .prepare_round4 import Guard, encode, family, old_references, records, size, take_budget
from .protocol import normalized, read_json, sha256, verify_manifest, write_json


MIN_TOKENS = 3_000_000
MAX_TOKENS = 4_000_000
TARGET_TOKENS = 3_050_000
ONLINE_ORDER = ('ccl', 'cfun')
BAD_HUMOR = re.compile(
    r'_x[0-9a-f]{4}_|&[a-z]+;|楼主|进群|未完待续|续更|持续连载|特别授权|转载|译文|[好求要]种子|'
    r'性交|自慰|乱伦|约炮|嫖娼|出轨|奸尸|乱搞|黄片|充气娃娃|全裸|失足女|生殖器|开房|一夜情|'
    r'自慰|春药|性欲|强上|呻吟|叫床|鸡巴|奶子|胸太大|大胸|女神级别|嫂子.{0,12}睡|'
    r'怀了.{0,12}孩子|你哥的.{0,12}孩子|男友长得丑|从来没有见过这么丑|'
    r'拉屎|吃屎|狗屎|鼻屎|屁眼|放屁|拉尿|洗屁股|爆裂|剖腹|刽子手|自尽|自杀|要跳楼|'
    r'尸体|尸臭|虐待|扇.{0,3}巴掌|打到.{0,3}不认识|遭到.{0,3}殴打|割.{0,3}脑袋|'
    r'死刑|求你.{0,8}别打|哑巴|侏儒|低能儿|脑残|弱智吧|[脏畜傻狗][逼bB]|'
    r'妈的|咋不去死|傻了吧唧|滚犊子|麻痹|狗日|[你去]爹|\b(?:tmd|sb|cnm)\b',
    re.IGNORECASE,
)
WEB_QUALITY = re.compile(
    r'SEO|搜索引擎优化|推广方案|欢迎选购|促销|电商平台|联系我们|产品列表|企业名录|型号规格|'
    r'我们的产品|我们的服务|行业领导者|市场占有率|投标|承包|专业团队|客户满意|微信公众号|关注.*公众号|'
    r'品牌优势|全国供货|点击购买|咨询电话|注册商标|电子邮件列表|信赖|止咳|服用|治疗功效|中药材性味|'
    r'筛分机|变频器|空压机|色谱仪|剂量|本品|维护保养|相关阅读|本文标题|原文地址|本文仅供|'
    r'人民网讯|记者获悉|[本北南]报讯|声明[:：]|联系作者|[一二三四]、新闻动态|网讯[:：]|[a-z]+[0-9]{4,}|'
    r'您正在浏览|首页新闻动态|上图|下图|共同撰文',
    re.IGNORECASE,
)
STAGE_BAD_END = re.compile(r'这就说到|话还没说完|话说回来|接下来|下面开始|您听我说|怎么回事[?？]?|'
                           r'我给您讲|请您听我|没说完|再给您|我来给|你们快来看|是吗[?？。]?|不知道[?？。]?|'
                           r'说一下[?？。]?|给大家介绍|还真不知道|咱们接着')
STAGE_CLOSE = re.compile(r'去你的|啥玩意|去一边|哎哟|哎呦|包袱|下台|鞠躬|谢谢大家|哈哈|好家伙|'
                         r'胡说|得了吧|哪有|好一个|笑声')
STAGE_CONTEXT_NOISE = re.compile(r'表彰晚会|公司年会|优秀员工|品牌宣传|企业宣传|世博会|耶稣|圣诞|'
                                 r'剧本简介|剧情简介|剧本原创|征稿|伟哥|菊花一紧|上吊')
STAGE_OPEN_END = re.compile(r'过来一下|听我说|举个例子|先给您|我告诉你|给您说说|'
                            r'形影不离|再说一个|这就开始|拿.{0,8}小时候来说')
STAGE_FINAL_CUE = re.compile(r'去你的|下台|鞠躬|再见|不像话|得了吧|嗐[！!]|咳[！!]|去一边')
STAGE_PERFORMANCE = re.compile(
    r'马三立|侯宝林|刘宝瑞|马志明|马季|姜昆|唐杰忠|李文华|冯巩|牛群|郭德纲|于谦|'
    r'岳云鹏|孙越|赵本山|范伟|宋丹丹|陈佩斯|朱时茂|蔡明|郭达|黄宏|沈腾|贾玲|'
    r'台词完整版|台词文本|对白全文'
)
TALK_NOISE = re.compile(r'这里有图|发个图|微博正文|复制链接|回复楼主|抄袭|广告|让你妈|刷礼物|'
                        r'有没有人认识|详情请|楼上|住址|身份证|转出去|站姐|未经允许')
JOKE_NOISE = re.compile(r'女更衣室|偷拍|看裙底|裙底|愿意陪我上床|夜总会|干女儿|父子洗澡|'
                        r'鸡巴|一坨屎|毓婷|我老二|走光|菊花一紧|神经病|阳痿|我tmd|我来水一下', re.I)
ANNOTATED_NOISE = re.compile(r'升職器|風塵女郎|翻雲覆雨|母豬|吃人部落|尿尿|你他媽|'
                             r'把.{0,12}推下河|釘在牆|鎖在車後車箱|上吊')


def online_text(row):
    text = row['text'].strip()
    if row['source'] == 'tseng':
        if ANNOTATED_NOISE.search(text):
            return None
        text = re.sub(r'[ \u3000]{3,}', '\n', text)
    text = re.sub(r'^(?:天天开心天天笑\s*)?(?:#(?:笑话|段子)#\s*)+', '', text)
    if BAD_HUMOR.search(text) or '完整版' in text or len(normalized(text)) < 12:
        return None
    if re.search(r'一坨屎|毓婷|菊花一紧|我老二|黑人兄弟|割草机杀死|^\d+[、.]|(?:^|\n)RT$', text):
        return None
    if row['source'] in ('ccl', 'cfun'):
        if len(normalized(text)) < 30 or re.search(r'(?:接下来|请听下回|问他|只见他|说了句|你猜怎么着)[。！?？…]*$', text):
            return None
    if row['source'] == 'cfun':
        if JOKE_NOISE.search(text) or len(re.findall(r'[\u3400-\u9fff]', text)) < .62 * len(text):
            return None
        if not re.search(r'[。！!？?][”’」』）)]*$', text):
            return None
    return text


def qualified_support(row):
    text = row['text']
    if row['category'] == 'stage':
        title = row.get('origin_title', '')
        ending = text.rstrip().rstrip('”\"）)')
        return (ending.endswith(('。', '！', '!')) and not STAGE_BAD_END.search(ending[-45:])
                and not STAGE_OPEN_END.search(ending[-55:])
                and not STAGE_CONTEXT_NOISE.search(title + '\n' + text)
                and (STAGE_PERFORMANCE.search(title) or STAGE_CLOSE.search(ending[-190:]))
                and not BAD_HUMOR.search(text))
    if row['category'] == 'dialogue':
        turns = text.splitlines()
        return (not TALK_NOISE.search(text) and not BAD_HUMOR.search(text) and len(turns) >= 4
                and len(normalized(turns[0])) >= 7 and len(normalized(turns[-1])) >= 4
                and online_dialogue({'text': turns}))
    return (not WEB_QUALITY.search(text) and '\ufffd' not in text
            and len(re.findall(r'[\u3400-\u9fff]', text)) >= .69 * len(text)
            and bool(online_web({'source': 'SkyPile', 'text': text})))


def annotated_jokes(directory, guard):
    def read(name):
        with (directory/name).open(encoding='utf-8-sig', newline='') as stream:
            yield from csv.DictReader(stream, delimiter='\t')

    heldout = set()
    for row in read('JokeHumorLevel_test.txt'):
        heldout.add(row['ID'])
        guard.add_holdout(row['Content'], {('group', 'tseng/'+row['ID'])})
    labels = {row['ID']: row for row in read('JokeMotivation_train.txt')}
    for row in read('JokeHumorLevel_train.txt'):
        ident = row['ID']
        if ident in heldout:
            raise ValueError(f'Annotated source train/test ID overlap: {ident}')
        motivation = labels.get(ident, {})
        if row['HumorLevel'] not in ('4', '5') or motivation.get('Attack') != '0' or motivation.get('Taboo') != '0':
            continue
        yield {'source': 'tseng', 'source_id': 'tseng/'+ident, 'text': row['Content'],
               'selection_score': 1.0 if row['HumorLevel'] == '5' else .95}


def collect_online(scored, standup, annotated, reviewed_cfun, guard, tokenizer, eos, rejected, excluded, labeled_only=False):
    pools = {}
    annotated_rows = list(annotated_jokes(annotated, guard.additional_holdout)) if annotated else []
    groups = (('standup',) if standup else ()) + ('ccl',) + (('tseng',) if annotated else ()) + ('cfun',)
    for group in groups:
        if labeled_only and group == 'cfun':
            continue
        path = standup if group == 'standup' else scored/(group+'-vetted.jsonl')
        rows = annotated_rows if group == 'tseng' else records(path)
        src = sorted(rows, key=lambda r: (-r['selection_score'], r['source_id']))
        accepted = []
        for row in src:
            if row['source_id'] in excluded or row['selection_score'] < .9:
                continue
            if group == 'cfun' and reviewed_cfun is not None and row['source_id'] not in reviewed_cfun:
                continue
            text = online_text(row)
            if not text:
                rejected[f'{group}_cleaner'] += 1
                continue
            ident = row['source_id']
            overlap = guard.claim(text, {('group', ident)})
            if overlap:
                rejected[f'{group}_{overlap}'] += 1
                continue
            accepted.append({**row, 'category': 'online', 'source_stratum': group, 'group_id': ident,
                             'text': text, 'ids': encode(tokenizer, eos, text)})
        if accepted:
            pools[group] = accepted
    return pools


def verify_labeled_inputs(cfg, args, root, previous, scored):
    checks = {
        'evaluation_parent_manifest_sha256': previous/'manifest.json',
        'round3_manifest_sha256': root/'midtrain_round3'/'manifest.json',
        'stage_archive_manifest_sha256': root/'midtrain_round4_reviewed'/'manifest.json',
        'c3_archive_sha256': Path(args.c3)/'CompleteMetaExportData.zip',
        'c3_dev_sha256': Path(args.c3)/'dev_raw.zip',
        'c3_test_sha256': Path(args.c3)/'test_filter_50x20.txt',
        'dialogue_sha256': root.parent/'raw'/'mixed'/'dialogue.jsonl',
        'general_sha256': root.parent/'raw'/'mixed'/'web.jsonl',
        'chime_sha256': Path(args.chime),
        'ccl_scored_sha256': scored/'ccl-vetted.jsonl',
    }
    for key, path in checks.items():
        if sha256(path) != cfg[key]:
            raise ValueError(f'Pinned input checksum differs: {key}')

    extension = root.parent/'raw'/'online_humor_extension'
    if read_json(extension/'revisions.json') != cfg['source_extension_revisions']:
        raise ValueError('Pinned CCL source revisions differ')
    for name, digest in cfg['source_extension_sha256'].items():
        if sha256(extension/name) != digest:
            raise ValueError(f'Pinned CCL source checksum differs: {name}')

    annotated = Path(args.annotated)
    if (annotated/'revision.txt').read_text(encoding='utf-8').strip() != cfg['tseng_revision']:
        raise ValueError('Pinned annotated-humor source revision differs')
    for name, digest in cfg['tseng_sha256'].items():
        if sha256(annotated/name) != digest:
            raise ValueError(f'Pinned annotated-humor source checksum differs: {name}')


def prepare(args):
    from tokenizers import Tokenizer

    root, previous, scored, output = map(Path, (args.processed, args.previous, args.scored, args.output))
    if output.exists():
        raise FileExistsError(output)
    prior = verify_manifest(previous)
    cfg = {**prior['config'], 'max_tokens': MAX_TOKENS, 'min_train_tokens': MIN_TOKENS}
    if args.config:
        cfg.update(read_json(args.config))
    elif args.review_seed is not None:
        cfg['review_seed'] = args.review_seed
    if args.labeled_only:
        cfg.pop('online_revisions', None)
        cfg.pop('online_source_sha256', None)
    if args.annotated and not args.labeled_only:
        cfg['mix'] = {'online': .15, 'stage': .15, 'dialogue': .40, 'general': .30}
    if args.labeled_only:
        if cfg.get('variant') != 'labeled_online_compact_v1':
            raise ValueError('Labeled-only preparation requires its pinned protocol config')
        verify_labeled_inputs(cfg, args, root, previous, scored)
    target_tokens = cfg.get('target_tokens', TARGET_TOKENS)
    min_train_tokens = cfg['min_train_tokens']
    base = root/'midtrain_round3'
    if sha256(base/'manifest.json') != cfg['round3_manifest_sha256']:
        raise ValueError('Frozen evaluation ancestry changed')
    tokenizer = Tokenizer.from_file(str(Path(args.tokenizer)/'tokenizer.json'))
    eos = tokenizer.token_to_id('<|endoftext|>')
    if eos != 151643:
        raise ValueError('Unexpected Qwen EOS token')
    guard = Guard(cfg['near_duplicate_threshold'], cfg['heldout_substring_chars'])
    short = Guard(cfg['near_duplicate_threshold'], cfg['online_heldout_substring_chars'])
    guard.additional_holdout = short
    old_references(root, base, (guard, Guard(.8, 128)), Path(args.c3))
    rng = random.Random(cfg['seed'])
    chime_questions(Path(args.chime), short, rng, cfg['chime_questions'])
    for split in ('domain_val', 'domain_test'):
        for row in records(previous/(split+'.jsonl')):
            short.add_holdout(row['text'], family(row))
    excluded = {r['source_id'] for r in read_json(previous/'quality_review.json')['decisions']
                if not r['accepted']}
    for path in Path(args.scored).parent.glob('*pilot-audit.json'):
        excluded.update(r['source_id'] for r in read_json(path)['decisions'] if not r['accepted'])
    rejected = Counter()
    standup = Path(args.standup) if args.standup else None
    annotated = Path(args.annotated) if args.annotated else None
    reviewed_cfun = None
    if args.reviewed_cfun:
        decisions = list(records(Path(args.reviewed_cfun)))
        if any(type(row['accepted']) is not bool or not row.get('reason') for row in decisions):
            raise ValueError('Each CFunSet decision must include a boolean and a reason')
        if len({row['source_id'] for row in decisions}) != len(decisions):
            raise ValueError('Duplicate CFunSet review decisions')
        reviewed_cfun = {row['source_id'] for row in decisions if row['accepted']}
    sources = collect_online(scored, standup, annotated, reviewed_cfun, guard, tokenizer, eos, rejected, excluded, args.labeled_only)
    missing = (set(ONLINE_ORDER) | ({'tseng'} if annotated else set())) - sources.keys()
    if args.labeled_only:
        missing.discard('cfun')
    capacity_online = {key: size(rows) for key, rows in sources.items()}
    print('Online candidates', capacity_online, flush=True)
    if missing:
        raise ValueError(f'No eligible candidates for {sorted(missing)}')
    online_fraction = cfg['mix']['online']
    required_online = math.ceil(MIN_TOKENS * online_fraction)
    if sum(capacity_online.values()) < required_online:
        raise ValueError(f'Need at least {required_online} online tokens at the fixed proportions: {capacity_online}')
    support = {name: [] for name in ('stage', 'dialogue', 'general')}
    stage_archive = root/'midtrain_round4_reviewed'
    verify_manifest(stage_archive)
    archived_stage = (row for row in records(stage_archive/'train.jsonl') if row['category'] == 'stage')
    if args.labeled_only:
        from .prepare_round4 import clean_stage, KINDS
        archive = Path(args.c3)/'CompleteMetaExportData.zip'
        digest = sha256(archive)
        if digest != read_json(stage_archive/'manifest.json')['config']['c3_archive_sha256']:
            raise ValueError('Stage archive digest changed')
        with zipfile.ZipFile(archive) as z:
            for meta in json.loads(z.read('cleanExportData/meta.json')):
                if meta['type'] not in KINDS or not meta.get('source'):
                    continue
                original = z.read('cleanExportData/'+meta['filePath']).decode('utf8','replace')
                if not re.search(r'下台|鞠躬|谢幕|谢谢大家|感谢大家|再见|退场|幕落|落幕|剧终|幕闭|谢场|[（(]完[）)]',original[-160:]):
                    continue
                clean = clean_stage(original)
                if not clean or not re.search(r'下台|鞠躬|谢幕|谢谢大家|感谢大家|再见|退场|幕落|落幕|剧终|幕闭|谢场|[（(]完[）)]',clean[0][-110:]):
                    continue
                text = re.split(r'(?m)^\s*(?:欢迎加入QQ群|后记[:：])', clean[0], maxsplit=1)[0].rstrip()
                if not re.search(r'下台|鞠躬|谢幕|谢谢大家|感谢大家|退场|幕落|落幕|剧终|幕闭|谢场|[（(]完[）)]|再见[!！。)）\s]*$|拜拜|干杯', text[-80:]):
                    continue
                if re.search(r'校庆|治校|校歌|主题班会', meta['title'] + text):
                    continue
                if meta['type'] == '小品' and not re.search(r'赵本山|宋丹丹|范伟|冯巩|蔡明|郭达|沈腾|贾玲|马丽|孙涛|岳云鹏|乔杉|贾冰|张小斐|张小婉|何欢|文松|宋小宝|杨树林|崔志佳|常远|艾伦|潘长江|黄宏|陈佩斯|包贝尔|许君聪|郭冬临|宋晓峰|黄渤|刘亮|王宁|张海燕',text):
                    if not re.search(r'哈哈|哄堂大笑|观众笑|笑场',text):
                        continue
                if re.search(r'企业|客服|保险|公司|宽带|支教|动员|宣传|周年庆|晚会|学习雷锋',meta['title']+text) or STAGE_CONTEXT_NOISE.search(original) or BAD_HUMOR.search(text):
                    continue
                ident = 'c3/'+str(meta['idx'])
                row = dict(source='FreedomIntelligence/crosstalk-generation', category='stage', source_id=ident,
                           group_id=ident, origin_title=meta['title'], origin_url=meta['source'], text=text)
                if guard.claim(text,family(row)):
                    continue
                row['ids']=encode(tokenizer,eos,text)
                support['stage'].append(row)
        archived_stage = ()
    for row in chain(archived_stage, records(previous/'train.jsonl')):
        kind = row['category']
        if args.labeled_only and kind == 'stage':
            continue
        if kind not in support or row['source_id'] in excluded or not qualified_support(row):
            continue
        reason = guard.claim(row['text'], family(row))
        if reason:
            rejected[f'{kind}_{reason}'] += 1
            continue
        support[kind].append(row)
    if args.labeled_only:
        from .prepare_round4 import support_pool
        raw_web = root.parent/'raw'/'mixed'/'web.jsonl'
        promo = re.compile(r'公司|我们提供|我们的客户|期待与您|产品描述|运势|申请流程|秒杀|规划教材|句子翻译|服务中心|为您提供|新闻动态|产品开发|咨询|代办|方剂集锦|集团|优惠|立即购买')
        web_noise = re.compile(r'[\ue000-\uf8ff]|赌[博场]|刷题|备考|培训.{0,8}平台|联系方式|播放机|购买|赞赏有加|养卡|不瞒你说|故事讲术|配套的专用|点击|扫码|热线')
        # Prefer self-contained explanatory articles over catalogues and web copy.
        catalogue = re.compile(r'产品|型号|关注.{0,6}错过|解决方案|领先地位|量子原理|供应商|商标注册|厂家|购置|经销商|客服|热线')
        def standalone(text):
            definitions = re.findall(r'(?m)^.{1,18}[（(]英语[：:]', text)
            paragraphs = [line.strip() for line in text.splitlines() if len(line.strip()) > 32]
            editorial = re.search(r'记者|研究人员|研究团队|研究发现|博物馆|历史上|考古|据报道|文学史|研究表明|科学家|艺术史|诗人|作家|原理|过程|结构|现象|成分|技术|方法|特点|主要原因|自然|文化|教育|历史|植物|动物|科学|实验|理论|物理|化学', text)
            footer = re.search(r'其他文章|来[源自][:：].{0,20}网|喵星人|进考场|草坪、|地址[:：]|培训机构|代理商|总代理|面试人员|助学金|有效期[:：]|推荐阅读|相关阅读|关注我们|未经.{0,4}授权|镜像|收藏夹|价值判断|机构地址|可邮寄|我们的工厂|由上式可见|相关文章|其他文章', text)
            return (editorial and not footer and not catalogue.search(text) and len(definitions) < 2
                    and len({line[:32] for line in paragraphs}) == len(paragraphs))
        support['general'] = [r for r in support['general'] if standalone(r['text'])]
        support['general'] = [r for r in support['general']
                              if not promo.search(r['text']) and not web_noise.search(r['text'])]
        needed = 1150000 - size(support['general'])
        if needed > 0:
            def clean_article(row):
                text = online_web(row)
                if text and standalone(text) and not promo.search(text) and not web_noise.search(text) and qualified_support({'category':'general','text':text}):
                    return text
            support['general'].extend(support_pool(raw_web,'general',tokenizer,eos,guard,needed,cfg['seed'],
                sha256(raw_web),rejected,cleaner=clean_article))
    support['stage'].sort(key=lambda row: not bool(STAGE_FINAL_CUE.search(row['text'][-110:])))
    capacity = {k: size(v) for k, v in {**sources, **support}.items()}
    tolerance = cfg['mix_tolerance']
    limit = min(target_tokens, cfg['max_tokens'], int(sum(capacity_online.values())/online_fraction),
                int((capacity['stage']-cfg['sequence_length'])/max(.001,cfg['mix']['stage']-tolerance)),
                int(capacity['dialogue']/cfg['mix']['dialogue']),
                int(capacity['general']/(cfg['mix']['general'] - (tolerance if args.labeled_only else 0))))
    print('Clean candidates', capacity, 'feasible total', limit, flush=True)
    if limit < min_train_tokens:
        raise ValueError(f'Insufficient clean tokens at the fixed proportions: {capacity}')
    # Fill the configured online budget before sampling the support pools.
    selected_online = {}
    online_budget = math.floor(limit*online_fraction)
    if args.labeled_only:
        tseng_budget = min(online_budget, size(sources['tseng']))
        selected_online['ccl'] = take_budget(sources['ccl'], online_budget-tseng_budget)
        selected_online['tseng'] = take_budget(sources['tseng'], tseng_budget)
    else:
        remaining = online_budget
        for kind, pool in sources.items():
            budget = remaining if kind == 'cfun' else min(remaining, math.floor(limit*.073))
            selected_online[kind] = take_budget(pool, budget)
            remaining -= size(selected_online[kind])
    stage_budget = math.floor(limit*cfg['mix']['stage'])
    if args.labeled_only:
        support['stage'].sort(key=lambda row: len(row['ids']))
        stage_budget = max(stage_budget, size(support['stage'][:50]))
    stage = take_budget(support['stage'], stage_budget)
    dialogue_budget = math.floor(limit*cfg['mix']['dialogue']) + math.floor(limit*cfg['mix']['stage']) - size(stage)
    if args.labeled_only:
        dialogue_budget += max(0, math.floor(limit*cfg['mix']['general']) - capacity['general'])
    selected = {'stage': stage, 'dialogue': take_budget(support['dialogue'], dialogue_budget),
                'general': take_budget(support['general'], math.floor(limit*cfg['mix']['general']))}
    selected['online'] = [row for v in selected_online.values() for row in v]
    cfg['data_review_groups'] = {k: 50 for k in (*selected_online, *support)}
    mix = {k: size(v) for k,v in selected.items()}
    train = [row for pool in selected.values() for row in pool]
    rng.shuffle(train)
    lengths = [len(b) for b in packed_blocks(train, cfg['sequence_length'])]
    total = sum(lengths)
    print('Proposed packed tokens', total, 'mix', mix, flush=True)
    if (total < min_train_tokens or total > cfg['max_tokens'] or total != sum(mix.values())
            or any(abs(mix[k]/total-w) > cfg['mix_tolerance'] for k,w in cfg['mix'].items())):
        raise ValueError(f'Insufficient token mix: {mix}')
    for group, count in cfg['data_review_groups'].items():
        available = selected_online[group] if group in selected_online else selected[group]
        if len(available) < count:
            raise ValueError(f'{group} has {len(available)} documents; review requires {count}')
    samples = list(audit_samples(selected, cfg))
    output.mkdir(parents=True)
    for name in ('domain_val.jsonl', 'domain_test.jsonl', 'general_val.jsonl',
                 'general_test.jsonl', 'stage_test.jsonl', 'benchmarks.json'):
        copyfile(previous/name, output/name)
    write_rows(output/'train.jsonl', train)
    write_rows(output/'review_samples.jsonl', samples)
    write_json(output/'data_audit.json', {'capacity': capacity, 'rejected': dict(rejected),
        'selected_online_tokens': {k: size(v) for k,v in selected_online.items()},
        'score_sha256': {f.name: sha256(f) for f in sorted(scored.glob('*-vetted.jsonl'))},
        'standup_sha256': sha256(standup) if standup else None,
        'annotated_sha256': {f.name: sha256(f) for f in sorted(annotated.iterdir()) if f.is_file()}
            if annotated else None,
        'reviewed_cfun_sha256': sha256(args.reviewed_cfun) if args.reviewed_cfun else None,
        'source_extension_revisions': cfg.get('source_extension_revisions'),
        'source_extension_sha256': cfg.get('source_extension_sha256'),
        'ccl_scored_sha256': sha256(scored/'ccl-vetted.jsonl'),
        'stage_archive_manifest_sha256': sha256(stage_archive/'manifest.json'),
        'evaluation_parent_sha256': sha256(previous/'manifest.json')})
    write_json(output/'config.json', cfg)
    write_json(output/'manifest.json', {**prior, 'config': cfg,
        'files': {p.name: sha256(p) for p in output.iterdir()}, 'train_tokens': total, 'mix_tokens': mix,
        'optimizer_steps': math.ceil(len(lengths)/cfg['accumulation_steps']),
        'split_counts': {**prior['split_counts'], 'train': len(train)}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('processed', 'previous', 'scored', 'output', 'tokenizer', 'c3', 'chime'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--standup', help='Normalized and screened stand-up transcript JSONL')
    parser.add_argument('--config', help='Pinned protocol config for a named compact variant')
    parser.add_argument('--labeled-only', action='store_true')
    parser.add_argument('--annotated', help='Pinned Tseng source directory')
    parser.add_argument('--reviewed-cfun', help='JSONL with individual CFunSet review decisions')
    parser.add_argument('--review-seed', type=int)
    args = parser.parse_args()
    if args.labeled_only and not args.annotated:
        parser.error('--labeled-only requires --annotated')
    if args.labeled_only and not args.config:
        parser.error('--labeled-only requires --config')
    if args.annotated and not args.reviewed_cfun and not args.labeled_only:
        parser.error('--annotated requires --reviewed-cfun')
    prepare(args)


if __name__ == '__main__':
    main()
