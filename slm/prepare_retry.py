"""Build fresh evaluation splits around the exact first-run training bytes."""
import argparse
import json
import math
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from .corpus import quality
from .prepare import ALLOWED
from .protocol import normalized, read_json, sha256, shingles, verify_manifest, write_json
from .train import rows


class OverlapIndex:
    """Find all pairs above the character 5-gram Jaccard threshold.

    If two sets qualify, their lexicographically first shared shingle must
    appear in both prefixes. Otherwise the remaining overlap is too small.
    """

    def __init__(self, threshold):
        ratio = Fraction(str(threshold))
        self.numerator, self.denominator = ratio.numerator, ratio.denominator
        self.documents = []
        self.postings = defaultdict(list)
        self.exact = set()

    def _prefix(self, terms):
        prefix_size = len(terms) - math.ceil(Fraction(len(terms) * self.numerator,
                                                      self.denominator)) + 1
        return sorted(terms)[:prefix_size]

    def _overlaps(self, terms, prefix):
        matches = {i for term in prefix for i in self.postings.get(term, ())}
        for i in matches:
            prior = self.documents[i]
            if (min(len(terms), len(prior)) * self.denominator
                    < max(len(terms), len(prior)) * self.numerator):
                continue
            overlap = len(terms & prior)
            union = len(terms) + len(prior) - overlap
            if overlap * self.denominator >= union * self.numerator:
                return True
        return False

    def contains(self, text):
        key = normalized(text)
        if key in self.exact:
            return True
        terms = shingles(key)
        return self._overlaps(terms, self._prefix(terms))

    def add(self, text, *, reference=False):
        key = normalized(text)
        if key in self.exact:
            return False
        terms = shingles(key)
        prefix = self._prefix(terms)
        if not reference and self._overlaps(terms, prefix):
            return False
        i = len(self.documents)
        self.documents.append(terms)
        self.exact.add(key)
        for term in prefix:
            self.postings[term].append(i)
        return True


def family_keys(row):
    keys = {('group', row['source'], row['group_id'])}
    if row['category'] == 'crosstalk':
        title = normalized(row.get('origin_title') or '')
        url = (row.get('origin_url') or '').split('#', 1)[0].strip().rstrip('/')
        if title:
            keys.add(('script_title', title))
        if url:
            keys.add(('script_url', url))
    return keys


def overlength_validation_rows(archive, old_audit):
    digest = sha256(archive)
    recorded = old_audit['sources']['crosstalk']['provenance_evidence']
    if digest not in [value for name, value in recorded.items()
                      if name.replace('\\', '/').endswith('/train_raw.zip')]:
        raise ValueError('Official train archive differs from audited source')
    with zipfile.ZipFile(archive) as source:
        for name in sorted(name for name in source.namelist() if name.endswith('.txt')):
            try:
                text = source.read(name).decode('utf-8').strip()
                metadata = json.loads(source.read(name[:-4] + '.cfg'))
            except (UnicodeError, KeyError, ValueError):
                continue
            if (len(text) <= 10000 or '\ufffd' in text or '\x00' in text
                    or not metadata.get('source') or not quality(text[-10000:], 'crosstalk')):
                continue
            identifier = 'train/' + Path(name).stem
            yield {'source': ALLOWED['crosstalk'], 'category': 'crosstalk', 'source_id': identifier,
                   'group_id': identifier, 'split_hint': 'train', 'text': text,
                   'origin_title': metadata.get('title', ''), 'origin_url': metadata['source'],
                   'archive_sha256': digest, 'validation_only_overlength': True}


def freeze(canonical, previous, official_train_archive, tokenizer, config, output):
    previous, output = Path(previous), Path(output)
    if output.exists():
        raise FileExistsError(output)
    old = verify_manifest(previous)
    if sha256(canonical) != old['input_sha256']:
        raise ValueError('Canonical corpus differs from the first-run source')
    for key in ('model', 'revision', 'seed', 'sequence_length', 'max_tokens', 'mix',
                'lora_rank', 'lora_alpha', 'lora_dropout', 'learning_rate',
                'weight_decay', 'warmup_ratio', 'accumulation_steps'):
        if old['config'][key] != config[key]:
            raise ValueError(f'First-run training parameter changed: {key}')

    index = OverlapIndex(config['near_duplicate_threshold'])
    claimed = set()
    benchmark = read_json(previous / 'benchmarks.json')
    for questions in benchmark.values():
        for question in questions:
            index.add(question['text'], reference=True)
    for split in ('train', 'domain_val', 'domain_test', 'general_val', 'general_test'):
        for row in rows(previous / (split + '.jsonl')):
            claimed.update(family_keys(row))
            index.add(row['text'], reference=True)

    pools = defaultdict(list)
    length = config['sequence_length']
    for row in [*rows(canonical), *overlength_validation_rows(official_train_archive,
                                                            read_json(previous / 'audit.json'))]:
        category = row['category']
        if row['source'] != ALLOWED[category]:
            raise ValueError('Unexpected canonical source')
        if category == 'dialogue' or family_keys(row) & claimed:
            continue
        ids = tokenizer.encode(row['text'].strip(), add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(ids) < 2:
            continue
        if category == 'crosstalk':
            stratum = 'short' if len(ids) < length else 'long'
            pools[row['split_hint'], stratum].append({**row, 'ids': ids[-length:],
                'length_stratum': stratum, 'full_token_count': len(ids)})
        else:
            if len(ids) > length:
                ids = ids[:length - 1] + [tokenizer.eos_token_id]
            pools['general', 'all'].append({**row, 'ids': ids})

    rng = random.Random(config['seed'])
    for pool in pools.values():
        pool.sort(key=lambda row: row['source_id'])
        rng.shuffle(pool)
    excluded = Counter()

    def claim(row):
        keys = family_keys(row)
        if keys & claimed:
            excluded['family'] += 1
            return False
        if not index.add(row['text']):
            excluded['text_overlap'] += 1
            return False
        claimed.update(keys)
        return True

    def take(pool, count):
        result = []
        for row in pool:
            if claim(row):
                result.append(row)
                if len(result) == count:
                    return result
        raise ValueError(f'Only {len(result)} independent rows available for quota {count}')

    long_count = config['domain_long_documents']
    short_count = config['domain_short_documents']
    # Reserve the smaller long-validation pool first. The official dev pool
    # has more long scripts and can yield equivalents when a family overlaps.
    splits = {
        'domain_val': take(pools['train', 'long'], long_count),
        'domain_test': take(pools['test', 'long'], long_count),
    }
    short_test = take(pools['test', 'short'], short_count)
    splits['domain_test'].extend(short_test)
    pool = pools['train', 'short']
    for reference in short_test:
        ranked = sorted(pool, key=lambda row: abs(len(row['ids']) - len(reference['ids'])))
        match = take(ranked, 1)[0]
        pool.remove(match)
        splits['domain_val'].append(match)
    count = config['eval_documents']
    general = take(pools['general', 'all'], 2 * count)
    splits['general_val'], splits['general_test'] = general[:count], general[count:]

    lengths = {}
    for split, data in splits.items():
        rng.shuffle(data)
        lengths[split] = sum(len(row['ids']) for row in data)
        if lengths[split] > config['eval_token_cap']:
            raise ValueError(f'{split} exceeds evaluation token cap')

    output.mkdir(parents=True, exist_ok=False)
    for name in ('train.jsonl', 'benchmarks.json', 'audit.json'):
        shutil.copyfile(previous / name, output / name)
    for split, data in splits.items():
        with (output / f'{split}.jsonl').open('x', encoding='utf-8', newline='\n') as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    files = {path.name: sha256(path) for path in sorted(output.iterdir())}
    if any(files[name] != old['files'][name] for name in ('train.jsonl', 'benchmarks.json', 'audit.json')):
        raise ValueError('Training data, audit or benchmarks changed while copying')
    write_json(output / 'manifest.json', {
        'config': config, 'files': files, 'input_sha256': old['input_sha256'],
        'prior_manifest_sha256': sha256(previous / 'manifest.json'),
        'train_tokens': old['train_tokens'], 'mix_tokens': old['mix_tokens'],
        'split_counts': {**{name: len(data) for name, data in splits.items()},
                         'train': old['split_counts']['train']},
        'evaluation_input_tokens': lengths,
        'domain_strata': {name: dict(Counter(row['length_stratum'] for row in data))
                          for name, data in splits.items() if name.startswith('domain')},
        'overlength_validation_rows': sum(row.get('validation_only_overlength', False)
                                          for row in splits['domain_val']),
        'excluded_while_selecting': dict(excluded),
        'dedup_method': 'Original group, normalized title, source URL, normalized text and exact 5-gram Jaccard via prefix filter',
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('canonical', 'previous', 'official-train-archive', 'tokenizer', 'output'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--config', default='configs/midtrain_retry.json')
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    freeze(args.canonical, args.previous, args.official_train_archive,
           tokenizer, read_json(args.config), args.output)


if __name__ == '__main__':
    main()
