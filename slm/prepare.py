"""Prepare traceable canonical JSONL with fixed source and split contracts."""
import argparse
import json
import random
from pathlib import Path
from .protocol import Deduplicator, read_json, write_json, sha256

ALLOWED = {'crosstalk': 'FreedomIntelligence/crosstalk-generation',
           'dialogue': 'LCCC', 'general': 'Ultra-FineWeb'}


def prepare(input_file, benchmark_file, audit_file, tokenizer, config, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    audit = read_json(audit_file)
    if audit.get('input_sha256') != sha256(input_file):
        raise ValueError('Audit must refer to these exact input bytes')
    for kind in ALLOWED:
        a = audit['sources'][kind]
        if not (a.get('reviewer') and a.get('provenance_evidence') and a.get('usage_terms')
                and a.get('sampled', 0) >= 50 and 0 <= a.get('passed', -1) <= a['sampled']
                and a['passed']/a['sampled'] >= .95):
            raise ValueError(f'Source/quality review incomplete: {kind}')
    bench = read_json(benchmark_file)
    if set(bench) != {'cmmlu', 'humorwb'} or len(bench['cmmlu']) != 670 or not bench['humorwb']:
        raise ValueError('Frozen CMMLU-670 and HumorWB required')
    dedup = Deduplicator(config['near_duplicate_threshold'])
    for tasks in bench.values():
        for row in tasks:
            dedup.add(row['text'])
    records, excluded, source_ids = [], 0, set()
    with open(input_file, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('category') not in ALLOWED or r.get('source') != ALLOWED[r['category']]:
                raise ValueError('Unknown/forbidden source; do not infer source from instruction')
            if not r.get('group_id') or not r.get('source_id') or not isinstance(r.get('text'), str):
                raise ValueError('text, original group_id and source_id required')
            if r.get('split_hint') not in ('train','test'):
                raise ValueError('Official split_hint required for every record')
            if r['split_hint']=='test' and r['category']!='crosstalk':
                raise ValueError('Only official crosstalk dev may have test hint')
            identity=(r['source'],r['source_id'])
            if identity in source_ids:
                raise ValueError('Repeated source_id; normalize original records before preparation')
            source_ids.add(identity)
            text = r['text'].strip()
            if len(text) < 10 or '\ufffd' in text or not dedup.add(text):
                excluded += 1
                continue
            ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            records.append({**r, 'ids': ids})
    rng = random.Random(config['seed'])
    groups = {}
    for r in records:
        groups.setdefault((r['source'], r['group_id']), []).append(r)
    grouped = list(groups.values())
    rng.shuffle(grouped)
    splits = {s: [] for s in ['domain_val', 'domain_test', 'general_val', 'general_test']}
    train = {k: [] for k in ALLOWED}
    counts = {k: 0 for k in splits}
    # Whole groups stay together. Unused members of held-out groups never train.
    for group in grouped:
        if len({r['split_hint'] for r in group})!=1:
            raise ValueError('Original group spans official splits')
        if group[0]['category']=='dialogue':
            train['dialogue'].extend(group)
            continue
        domain = 'general' if group[0]['category'] == 'general' else 'domain'
        if any(('general' if r['category']=='general' else 'domain') != domain for r in group):
            raise ValueError('Mixed-domain original group')
        if group[0]['split_hint']=='test':
            dest='domain_test' if len(splits['domain_test'])<config['eval_documents'] else 'unused'
        else:
            dest=next((s for s in [domain+'_val']+(['general_test'] if domain=='general' else [])
                       if len(splits[s]) < config['eval_documents']), None)
        if dest:
            if dest=='unused':continue
            for r in group:
                # Keep the closing context, where a punchline often appears.
                if domain=='domain':
                    clipped={**r,'ids':r['ids'][-config['sequence_length']:]}
                elif len(r['ids'])>config['sequence_length']:
                    clipped={**r,'ids':r['ids'][:config['sequence_length']-1]+[tokenizer.eos_token_id]}
                else:
                    clipped=r
                if (len(splits[dest]) < config['eval_documents'] and
                        counts[dest]+len(clipped['ids']) <= config['eval_token_cap']):
                    splits[dest].append(clipped)
                    counts[dest] += len(clipped['ids'])
        else:
            for r in group:
                train[r['category']].append(r)
    if any(len(v) != config['eval_documents'] for v in splits.values()):
        raise ValueError('Insufficient independent evaluation documents; discuss reduced size first')
    # Shrink all categories together if one source is scarce; never oversample.
    target = min(config['max_tokens'], min(int(sum(len(r['ids']) for r in train[k])/w)
                 for k,w in config['mix'].items()))
    selected, actual = [], {}
    for k,w in config['mix'].items():
        total = 0
        for r in train[k]:
            if total+len(r['ids']) <= int(target*w):
                selected.append(r)
                total += len(r['ids'])
        actual[k] = total
    total = sum(actual.values())
    if total < config['sequence_length']*config['accumulation_steps']:
        raise ValueError('Not enough training data')
    if any(abs(actual[k]/total-w) > .01 for k,w in config['mix'].items()):
        raise ValueError('Whole-document sampling cannot meet mix within 1 percentage point')
    rng.shuffle(selected)
    splits['train'] = selected
    if any(r['split_hint']=='test' for r in splits['train']):
        raise ValueError('Official dev leaked into train')
    identities={name:{(r['source'],r['group_id']) for r in rows} for name,rows in splits.items()}
    if any(identities[a]&identities[b] for i,a in enumerate(identities) for b in list(identities)[i+1:]):
        raise ValueError('Original document group leaked across splits')
    files = {}
    for name, rows in splits.items():
        p = out/(name+'.jsonl')
        with p.open('w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False)+'\n')
        files[p.name] = sha256(p)
    write_json(out/'benchmarks.json', bench)
    files['benchmarks.json'] = sha256(out/'benchmarks.json')
    write_json(out/'audit.json', audit)
    files['audit.json'] = sha256(out/'audit.json')
    write_json(out/'manifest.json', {'config': config, 'files': files,
        'input_sha256': sha256(input_file), 'excluded': excluded, 'train_tokens': total,
        'mix_tokens': actual, 'split_counts': {k:len(v) for k,v in splits.items()},
        'group_overlap_count':0,'dedup_method':'exact normalized match; 64 bottom-k hashed 5-grams, 16 LSH bands, then exact Jaccard>=0.8 on candidates; LSH has false-negative risk'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ['input', 'benchmarks', 'audit', 'tokenizer', 'output']:
        p.add_argument('--'+arg, required=True)
    p.add_argument('--config', default='configs/midtrain.json')
    args = p.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    prepare(args.input, args.benchmarks, args.audit, tokenizer, read_json(args.config), args.output)


if __name__ == '__main__':
    main()
