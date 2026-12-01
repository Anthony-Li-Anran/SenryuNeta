"""清洗候选池、跨来源去重、独立划分、按 token 配额打包。不会启动训练。"""
import argparse
from array import array
from collections import Counter
import hashlib
import json
import math
import random
import re
import time
import unicodedata
from pathlib import Path
import numpy as np
import torch
from datasketch import MinHash, MinHashLSH
from transformers import AutoTokenizer
from training_utils import sha256, write_json


def clean(value):
    if isinstance(value,list):
        # LCCC 的中文分词空格可去除，英文词间空格必须保留。
        value='\n'.join(re.sub(r'(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff，。！？、])','',str(x)) for x in value)
    if not isinstance(value,str):return '', 'invalid_type'
    text=unicodedata.normalize('NFC',value).replace('\r\n','\n').strip()
    if '\ufffd' in text:return '', 'encoding'
    lines=[x.strip() for x in text.splitlines() if x.strip()]
    lines=[x for x in lines if not re.search(r'关注.{0,12}公众号|扫描.{0,8}二维码|点赞.{0,8}在看|免责声明|点击.{0,8}关注',x)]
    text='\n'.join(lines)
    if len(text)<20:return '', 'short'
    if len(text)>30000:return '', 'oversized'
    if re.search(r'招商加盟|咨询热线|订购热线|加微信.{0,8}购买|联系电话.{0,6}\d{5}',text):return '', 'advertising'
    if re.search(r'特惠价|限时抢购|赠完即止|订购\s*\d+|原价.{0,30}(?:现价|现仅|现售|优惠价)',text):return '', 'sales_promotion'
    if re.search(r'国彩盘口|竞彩推荐|天天红单|稳赚不赔|包赢包赚',text):return '', 'betting_promotion'
    if len(re.findall(r'如[图表]|下[图表]|见[图表]|图中|表中|扫描二维码',text))>=2:return '', 'missing_image'
    navigation={'产品检索','客户支持','联系我们','公司简介','产品购买','售后支持','了解更多','企业文化','管理层信息','全球销售网点','Cookies政策','知悉并继续','商标商号许可'}
    if sum(line in navigation for line in lines)>=5:return '', 'navigation_boilerplate'
    if re.search(r'(.)\1{15,}',text):return '', 'repetition'
    if len(lines)>5 and len(set(lines))/len(lines)<.6:return '', 'duplicate_lines'
    sentences=[s.strip() for s in re.split(r'[。！？!?]+',text) if len(s.strip())>=10]
    if len(sentences)>=8 and len(set(sentences))/len(sentences)<.6:return '', 'duplicate_sentences'
    if len(re.findall(r'[\u3400-\u9fff]',text))/len(text)<.3:return '', 'language'
    return text,None


def fingerprint(text):
    return hashlib.sha256(re.sub(r'\s+','',text).encode('utf-8')).hexdigest()


def minhash(text):
    normalized=re.sub(r'\s+','',text)
    m=MinHash(num_perm=64,seed=42)
    m.update_batch([normalized[i:i+5].encode('utf-8') for i in range(max(1,len(normalized)-4))])
    return m


def heldout_blocks(documents, tokenizer, seq, token_limit):
    inputs,labels,groups=[],[],[]
    count=0
    for key,text in documents:
        ids=tokenizer.encode(text,add_special_tokens=False)+[tokenizer.eos_token_id]
        for start in range(0,len(ids)-1,seq-1):
            chunk=ids[start:start+seq]
            inputs.append(chunk+[tokenizer.pad_token_id]*(seq-len(chunk)))
            labels.append(chunk+[-100]*(seq-len(chunk)))
            groups.append(key)
            count+=len(chunk)-1
        if count>=token_limit:break
    if not inputs:raise ValueError('No held-out documents; increase candidate pool')
    return {'input_ids':torch.tensor(inputs),'labels':torch.tensor(labels),'groups':groups},count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('Data/raw/mixed'))
    p.add_argument('--output',type=Path,default=Path('Data/processed/mixed'))
    p.add_argument('--tokenizer',type=Path,default=Path('artifacts/tokenizer'))
    p.add_argument('--tokens',type=int,default=80_000_000)
    p.add_argument('--sequence-length',type=int,default=512)
    p.add_argument('--weights',default='0.7,0.2,0.1')
    p.add_argument('--holdout-tokens',type=int,default=100_000)
    p.add_argument('--near-threshold',type=float,default=.85)
    p.add_argument('--exclude',type=Path,help='JSONL with text fields for known evaluation contamination exclusion')
    p.add_argument('--wait-for-sources',type=float,default=0,help='Maximum seconds to wait for remaining source manifests while processing completed sources')
    a=p.parse_args()
    weights=[float(x) for x in a.weights.split(',')]
    if len(weights)!=3 or min(weights)<0 or not math.isclose(sum(weights),1.) or not 2<=a.sequence_length<=1024 or a.tokens<a.sequence_length or a.holdout_tokens<1 or not 0<a.near_threshold<1:p.error('Invalid preparation settings')
    a.output.mkdir(parents=True,exist_ok=True)
    if any(a.output.iterdir()):p.error('Output must be empty')
    wait_deadline=time.monotonic()+a.wait_for_sources
    def read_sources():
        path=a.input/'fetch_manifest.json'
        if not path.exists() and a.wait_for_sources>0:path=a.input/'fetch_manifest.partial.json'
        return json.loads(path.read_text(encoding='utf-8'))
    source_manifest=read_sources()
    tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    if tokenizer.eos_token_id!=151643:raise ValueError('Unexpected tokenizer')
    for name,digest in source_manifest['tokenizer_files'].items():
        if sha256(a.tokenizer/name)!=digest:raise ValueError('Tokenizer differs from fetched candidate pool')
    exact=set()
    lsh=MinHashLSH(threshold=a.near_threshold,num_perm=64)
    exclusion_phrases=[]
    if a.exclude:
        for line in a.exclude.read_text(encoding='utf-8').splitlines():
            text=json.loads(line)['text'];key=fingerprint(text)
            if key not in exact:lsh.insert(key,minhash(text));exact.add(key)
            normalized=re.sub(r'\s+','',text)
            if len(normalized)>=20:exclusion_phrases.append(re.escape(normalized))
    exclusion_pattern=re.compile('|'.join(sorted(set(exclusion_phrases)))) if exclusion_phrases else None
    pools={}
    audits={}
    validation={}
    names=['web','rewrite','dialogue']
    quotas=np.floor(np.array(weights)*(a.tokens//a.sequence_length)).astype(int)
    quotas[int(np.argmax(weights))]+=a.tokens//a.sequence_length-int(quotas.sum())
    for index,name in enumerate(names):
        while True:
            source_manifest=read_sources()
            spec=next((s for s in source_manifest['sources'] if s['name']==name),None)
            if spec is not None:break
            if time.monotonic()>=wait_deadline:raise TimeoutError(f'Source {name} is not complete')
            print(f'Waiting for completed source: {name}',flush=True)
            time.sleep(30)
        path=a.input/(name+'.jsonl')
        if sha256(path)!=spec['sha256']:raise ValueError('Raw file checksum mismatch')
        train_tokens=array('I');dev=[];test=[]
        counts=Counter();examples={'retained':[],'removed':[]}
        audit_rng=random.Random(42+index)
        audit_seen=Counter()
        def sample_example(category, record):
            audit_seen[category]+=1
            position=audit_rng.randrange(audit_seen[category])
            if len(examples[category])<100:examples[category].append(record)
            elif position<100:examples[category][position]=record
        for line in path.open(encoding='utf-8'):
            raw=json.loads(line)
            text,reason=clean(raw['text'])
            counts['read']+=1
            if counts['read']%5000==0:
                print(json.dumps({'source':name,'read':counts['read'],'retained':counts['retained'],'training_tokens':len(train_tokens)}),flush=True)
            if not reason and exclusion_pattern and exclusion_pattern.search(re.sub(r'\s+','',text)):
                reason='evaluation_overlap'
            if not reason:
                key=fingerprint(text)
                m=minhash(text)
                if key in exact or lsh.query(m):reason='duplicate_or_near_duplicate'
            if reason:
                counts[reason]+=1
                sample_example('removed',{'reason':reason,'text':raw['text']})
                continue
            exact.add(key);lsh.insert(key,m)
            # All retained clusters are represented once globally before splitting.
            bucket=int(key[:8],16)%100
            if bucket<2:dev.append((key,text))
            elif bucket<4:test.append((key,text))
            else:
                tokens=tokenizer.encode(text,add_special_tokens=False)+[tokenizer.eos_token_id]
                train_tokens.extend(tokens)
                counts['training_documents']+=1
            counts['retained']+=1
            sample_example('retained',{'id':key,'source':raw.get('source'),'text':text})
        n=len(train_tokens)//a.sequence_length
        if n<quotas[index]:raise ValueError(f'{name}: only {n} clean blocks, need {quotas[index]}; fetch more, do not repeat silently')
        pool=np.array(train_tokens[:n*a.sequence_length],dtype=np.uint32).reshape(n,a.sequence_length)
        np.random.default_rng(42+index).shuffle(pool)
        pools[name]=pool[:quotas[index]].copy()
        counts['available_training_tokens']=len(train_tokens)
        counts['selected_training_tokens']=int(quotas[index]*a.sequence_length)
        counts['validation_documents']=len(dev);counts['test_documents']=len(test)
        for split,docs in [('validation',dev),('test',test)]:
            random.Random(42).shuffle(docs)
            if name=='rewrite':continue  # synthetic siblings are not independent validation evidence
            data,count=heldout_blocks(docs,tokenizer,a.sequence_length,a.holdout_tokens)
            torch.save(data,a.output/f'{split}_{name}.pt')
            if split=='validation':validation[name]={'file':f'{split}_{name}.pt','weight':.8 if name=='web' else .2,'targets':count}
        audits[name]=dict(counts)
        write_json(a.output/f'audit_{name}.json',{'counts':dict(counts),'examples':examples})
    mixed=np.concatenate([pools[n] for n in names],axis=0)
    np.random.default_rng(42).shuffle(mixed)
    np.save(a.output/'train.npy',mixed)
    files={p.name:sha256(p) for p in a.output.iterdir() if p.suffix in ['.npy','.pt']}
    source_manifest=json.loads((a.input/'fetch_manifest.json').read_text(encoding='utf-8'))
    manifest={'schema':1,'sequence_length':a.sequence_length,'weights':dict(zip(names,weights)),
        'seed':42,'input_tokens':int(mixed.size),'validation':validation,'files':files,
        'sources':source_manifest,'audits':audits,'near_duplicate_threshold':a.near_threshold,
        'exclusion_sha256':sha256(a.exclude) if a.exclude else None,
        'limitations':['MinHash approximate matching can miss semantic rewrites; independent final evaluation still required',
                      'Heuristic filters and sample examples require review before training']}
    write_json(a.output/'manifest.json',manifest)
    print(json.dumps({'input_tokens':int(mixed.size),'audits':audits}),flush=True)


if __name__=='__main__':main()
