"""Freeze the rescored network-humor blend against the existing sealed splits."""
import argparse
import math
import random
from collections import Counter
from pathlib import Path
from shutil import copyfile

from .packing import packed_blocks
from .prepare_online import audit_samples, chime_questions, write_rows
from .prepare_round4 import Guard, encode, family, old_references, records, size, take_budget
from .protocol import read_json, sha256, verify_manifest, write_json


BUDGETS = {'bilibili': 500000, 'ruozhiba': 350000, 'cfun': 300000, 'ccl': 100000}
MIN_SCORE = .90
TARGET = 5005000


def choose_scored(group, directory, limit, guard, tokenizer, eos, rejected, excluded):
    # Scores only prioritize original human text. Training never sees labels or prompts.
    scores = {}
    for path in sorted(directory.glob(group+'-*.jsonl')):
        for row in records(path):
            ident = row['source_id']
            if ident in excluded or row['selection_score'] < MIN_SCORE:
                continue
            if ident in scores:
                raise ValueError(f'Overlapping scoring shards: {ident}')
            scores[ident] = row
    ranked = sorted(scores.values(), key=lambda row: (-row['selection_score'], row['source_id']))
    picked, tokens = [], 0
    for row in ranked:
        ids = encode(tokenizer, eos, row['text'])
        if tokens + len(ids) > limit:
            continue
        ident = row['source_id']
        reason = guard.claim(row['text'], {('group', ident)})
        if reason:
            rejected[f'{group}_{reason}'] += 1
            continue
        picked.append({**row, 'source_stratum': group, 'group_id': ident, 'category': 'online', 'ids': ids})
        tokens += len(ids)
        if tokens == limit:
            break
    return picked


def freeze(args):
    from tokenizers import Tokenizer

    pilot = read_json(args.pilot_audit)
    if (pilot.get('status') != 'passed' or pilot.get('scored_rows', 0) < 5000
            or pilot.get('accepted', 0) < 45 or pilot.get('sample_rows') != 50):
        raise ValueError('Bilibili pilot failed semantic review')
    previous, raw, output = map(Path, (args.previous, args.raw, args.output))
    if output.exists():
        raise FileExistsError(output)
    prior = verify_manifest(previous)
    revisions = read_json(raw/'revisions.json')
    source_hashes = {name: sha256(raw/name) for name in ('bilibili.csv', 'ccl_train.csv', 'selector_hashes.json')}
    cfg = {**prior['config'], 'max_tokens': TARGET, 'review_seed': prior['config']['review_seed']+1,
           'source_selection_minimum': MIN_SCORE, 'source_extension_revisions': revisions,
           'source_extension_hashes': source_hashes, 'online_submix_tokens': BUDGETS,
           'data_review_groups': {k: 50 for k in (*BUDGETS, 'stage', 'dialogue', 'general')}}
    tokenizer = Tokenizer.from_file(str(Path(args.tokenizer)/'tokenizer.json'))
    eos = tokenizer.token_to_id('<|endoftext|>')
    if eos != 151643:
        raise ValueError('Unexpected Qwen EOS token')
    rng = random.Random(cfg['seed'])
    guard = Guard(cfg['near_duplicate_threshold'], cfg['heldout_substring_chars'])
    short = Guard(cfg['near_duplicate_threshold'], cfg['online_heldout_substring_chars'])
    guard.additional_holdout = short
    c3 = Path(args.c3)
    base = previous.parent/'midtrain_round3'
    if sha256(base/'manifest.json') != cfg['round3_manifest_sha256']:
        raise ValueError('Frozen stage reference manifest changed')
    old_references(previous.parent, base, (guard, Guard(.8, 128)), c3)
    chime_questions(Path(args.chime), short, rng, cfg['chime_questions'])
    for split in ('domain_val', 'domain_test'):
        for row in records(previous/(split+'.jsonl')):
            short.add_holdout(row['text'], family(row))
    excluded = {r['source_id'] for r in read_json(previous/'quality_review.json')['decisions']
                if not r['accepted']}
    rejected = Counter()
    scored = Path(args.scored)
    online = []
    counts = {}
    for group, requested in BUDGETS.items():
        limit = math.floor(TARGET * (requested/5000000))
        picked = choose_scored(group, scored, limit, guard, tokenizer, eos, rejected, excluded)
        counts[group] = size(picked)
        online.extend(picked)
    print('Selected network source tokens', counts, flush=True)
    if any(counts[k] < want-200 for k, want in BUDGETS.items()):
        raise ValueError(f'Network sources below the frozen quotas: {counts}')
    candidates = {'stage': [], 'dialogue': [], 'general': []}
    for row in records(previous/'train.jsonl'):
        kind = row['category']
        if kind not in candidates:
            continue
        reason = guard.claim(row['text'], family(row))
        if reason:
            rejected[f'{kind}_{reason}'] += 1
            continue
        candidates[kind].append(row)
    selected = {'online': online, **{k: take_budget(v, int(TARGET*cfg['mix'][k]))
                                    for k, v in candidates.items()}}
    train = [row for rows in selected.values() for row in rows]
    rng.shuffle(train)
    lengths = [len(block) for block in packed_blocks(train, cfg['sequence_length'])]
    mix = {k: size(v) for k, v in selected.items()}
    tokens = sum(lengths)
    if (tokens < cfg['min_train_tokens'] or tokens != sum(mix.values())
            or any(abs(mix[k]/tokens-w) > cfg['mix_tolerance'] for k, w in cfg['mix'].items())):
        raise ValueError(f'Approved proportions unavailable: {mix}')
    samples = list(audit_samples(selected, cfg))
    output.mkdir(parents=True)
    for name in ('domain_val.jsonl', 'domain_test.jsonl', 'general_val.jsonl',
                 'general_test.jsonl', 'stage_test.jsonl', 'benchmarks.json'):
        copyfile(previous/name, output/name)
    write_rows(output/'train.jsonl', train)
    write_rows(output/'review_samples.jsonl', samples)
    write_json(output/'data_audit.json', {'source_tokens': counts, 'rejected': dict(rejected),
        'pilot_audit_sha256': sha256(args.pilot_audit),
        'score_files': {f.name: sha256(f) for f in sorted(scored.glob('*.jsonl'))},
        'comparison_manifest_sha256': sha256(previous/'manifest.json')})
    write_json(output/'manifest.json', {**prior, 'config': cfg,
        'files': {p.name: sha256(p) for p in output.iterdir()},
        'train_tokens': tokens, 'mix_tokens': mix,
        'split_counts': {**prior['split_counts'], 'train': len(train)},
        'optimizer_steps': math.ceil(len(lengths)/cfg['accumulation_steps'])})
    print('Frozen token counts', mix, tokens, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('previous', 'raw', 'output', 'tokenizer', 'c3', 'chime', 'scored', 'pilot-audit'):
        parser.add_argument('--'+key, required=True)
    freeze(parser.parse_args())


if __name__ == '__main__':
    main()
