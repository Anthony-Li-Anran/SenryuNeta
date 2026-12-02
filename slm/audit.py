"""Record a reproducible structural quality audit; human quality remains separate."""
import argparse
import json
import random
from pathlib import Path
from .corpus import quality
from .prepare import ALLOWED
from .protocol import read_json,sha256,write_json


def audit(input_path,output,seed=42):
    source=Path(input_path);provenance=read_json(str(source)+'.provenance.json')
    if provenance['output_sha256']!=sha256(source):raise ValueError('Canonical corpus changed')
    categories={k:[] for k in ALLOWED}
    with source.open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row['category'] not in ALLOWED or row['source']!=ALLOWED[row['category']]:
                raise ValueError('Unapproved source/category')
            if row['category']=='crosstalk' and (not row.get('origin_url') or not row.get('archive_sha256')):
                raise ValueError('Missing script provenance')
            categories[row['category']].append(row)
    rng=random.Random(seed);result={}
    for k,rows in categories.items():
        if len(rows)<50:raise ValueError('Insufficient audit candidates')
        sample=rng.sample(rows,50)
        passed=sum(quality(r['text'],k) for r in sample)
        result[k]={'reviewer':'slm.audit structural checks, not human content review',
            'provenance_evidence':provenance['sources'],
            'usage_terms':'Official upstream repository/dataset terms; user to verify downstream sharing rights',
            'sampled':50,'passed':passed,'sample_source_ids':[r['source_id'] for r in sample]}
    write_json(output,{'input_sha256':sha256(source),'seed':seed,'sources':result,
        'scope':'Encoding, structure and declared provenance only; semantic quality not certified'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();audit(a.input,a.output)
