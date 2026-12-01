"""按固定版本、分散分片流式取得候选池；在本机运行，不需要 GPU。"""
import argparse
import fnmatch
import json
import random
import time
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, snapshot_download
from transformers import AutoTokenizer
from training_utils import sha256, write_json

TOKENIZER_REVISION = 'da05741fc6420bf928f7e1eaacd5210b8a4c1b64'


def sample_shard(fs, repo, revision, filename, seed):
    rng=random.Random(seed)
    with fs.open(f'datasets/{repo}@{revision}/{filename}','rb') as stream:
        parquet=pq.ParquetFile(stream)
        groups=list(range(parquet.num_row_groups));rng.shuffle(groups)
        for group in groups:
            for batch in parquet.iter_batches(batch_size=512,row_groups=[group]):
                rows=batch.to_pylist();rng.shuffle(rows)
                yield from rows


def round_robin(streams):
    active=list(streams)
    while active:
        for stream in active[:]:
            try:yield next(stream)
            except StopIteration:active.remove(stream)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/data_sources.json'))
    p.add_argument('--output',type=Path,default=Path('Data/raw/mixed'))
    p.add_argument('--tokenizer',type=Path,default=Path('artifacts/tokenizer'))
    p.add_argument('--tokens',type=int,default=80_000_000)
    p.add_argument('--pool-factor',type=float,default=1.5)
    p.add_argument('--shards',type=int,default=8)
    p.add_argument('--max-hours',type=float,default=3)
    a=p.parse_args()
    if a.tokens<1 or a.pool_factor<1 or a.shards<1 or a.max_hours<=0:p.error('Invalid sampling limits')
    a.output.mkdir(parents=True,exist_ok=True)
    if any(a.output.iterdir()):p.error('Use an empty output directory; never silently mix dataset versions')
    if not (a.tokenizer/'tokenizer.json').exists():
        snapshot_download('Qwen/Qwen3-0.6B-Base',revision=TOKENIZER_REVISION,
            allow_patterns=['tokenizer.json','tokenizer_config.json'],local_dir=a.tokenizer)
    tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    config=json.loads(a.config.read_text(encoding='utf-8'))
    api=HfApi()
    started=time.monotonic()
    result={'seed':config['seed'],'tokenizer_files':{n:sha256(a.tokenizer/n) for n in ['tokenizer.json','tokenizer_config.json']},'sources':[]}
    for spec in config['sources']:
        revision=api.dataset_info(spec['repo'],revision=spec['revision']).sha
        files=sorted(f for f in api.list_repo_files(spec['repo'],repo_type='dataset',revision=revision) if fnmatch.fnmatch(f,spec['pattern']))
        if not files:raise ValueError(f"No files match {spec['name']}: {spec['pattern']}")
        rng=random.Random(config['seed'])
        chosen=rng.sample(files,min(a.shards,len(files)))
        fs=HfFileSystem(token=False)
        streams=[sample_shard(fs,spec['repo'],revision,name,config['seed']+i) for i,name in enumerate(chosen)]
        # Round-robin across separately shuffled shards avoids a single file-prefix sample.
        stream=round_robin(streams)
        dest=a.output/(spec['name']+'.jsonl')
        tokens,documents=0,0
        quota=int(a.tokens*spec['weight']*a.pool_factor)
        with dest.open('w',encoding='utf-8') as f:
            for row in stream:
                if time.monotonic()-started>a.max_hours*3600:raise TimeoutError('Candidate fetch time budget reached; output is incomplete')
                value=row[spec['field']]
                text='\n'.join(value) if isinstance(value,list) else value
                if not isinstance(text,str) or not text.strip():continue
                count=len(tokenizer.encode(text,add_special_tokens=False))+1
                f.write(json.dumps({'text':value,'source':row.get('source',spec['name']),'uid':row.get('uid')},ensure_ascii=False)+'\n')
                tokens+=count
                documents+=1
                if tokens>=quota:break
        if tokens<quota:raise ValueError(f'Insufficient sampled data for {spec["name"]}; select more shards explicitly')
        result['sources'].append({**spec,'resolved_revision':revision,'files':chosen,'local_file':str(dest),
            'sha256':sha256(dest),'candidate_tokens':tokens,'documents':documents})
        write_json(a.output/'fetch_manifest.partial.json',result)
        print(json.dumps({'source':spec['name'],'tokens':tokens,'documents':documents}),flush=True)
    write_json(a.output/'fetch_manifest.json',result)
    print('Candidate pool complete. Inspect quality before preparing training data.',flush=True)


if __name__=='__main__':main()
