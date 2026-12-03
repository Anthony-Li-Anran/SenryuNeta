"""Seal the frozen training package after every fixed sample has been reviewed."""
import argparse
from pathlib import Path

from .prepare_round4 import records
from .protocol import read_json, sha256, verify_manifest, write_json


def seal(directory, decisions_path, reviewer):
    directory = Path(directory)
    manifest = verify_manifest(directory)
    if 'quality_review.json' in manifest['files']:
        raise ValueError('Package already sealed')
    samples = list(records(directory/'review_samples.jsonl'))
    review = read_json(decisions_path)
    by_id = {row['source_id']: row for row in review}
    if len(by_id) != len(review) or set(by_id) != {r['source_id'] for r in samples}:
        raise ValueError('Review must contain one decision for every fixed sample')
    if any(type(r.get('accepted')) is not bool or not r.get('reason') for r in review):
        raise ValueError('Every sample needs a boolean decision and a reason')
    expected = manifest['config'].get('data_review_groups')
    if expected:
        scopes = {name: [r for r in samples if r['review_group'] == name] for name in expected}
        if sum(map(len, scopes.values())) != len(samples) or any(
            len(scopes[name]) != count for name, count in expected.items()
        ):
            raise ValueError('Review sample sizes do not match the approved protocol')
    else:
        scopes = {
            'stage': [r for r in samples if r['category'] == 'stage' and r['new_stage']],
            'long_stage': [r for r in samples if r['category'] == 'stage' and r['new_stage'] and r['align_tail']],
            'dialogue': [r for r in samples if r['category'] == 'dialogue'],
            'general': [r for r in samples if r['category'] == 'general'],
        }
        if any(len(scopes[k]) != v for k, v in {'stage': 100, 'dialogue': 50, 'general': 50}.items()) \
                or len(scopes['long_stage']) < 50:
            raise ValueError('Review sample sizes do not match the approved protocol')
    groups = {}
    for name, rows in scopes.items():
        count = len(rows)
        accepted = sum(by_id[r['source_id']]['accepted'] for r in rows)
        groups[name] = {'reviewed': count, 'accepted': accepted, 'rate': accepted/count}
    passed = all(g['rate'] >= manifest['config']['data_review_minimum'] for g in groups.values())
    report = {'status': 'passed' if passed else 'not_passed', 'reviewer': reviewer,
              'groups': groups, 'sample_sha256': manifest['files']['review_samples.jsonl'],
              'decisions': review}
    file = directory/'quality_review.json'
    write_json(file, report)
    manifest['files'][file.name] = sha256(file)
    write_json(directory/'manifest.json', manifest)
    if not passed:
        raise ValueError(f'Semantic quality review did not pass: {groups}')
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--decisions', required=True)
    parser.add_argument('--reviewer', required=True)
    args = parser.parse_args()
    print(seal(args.data, args.decisions, args.reviewer))


if __name__ == '__main__':
    main()
