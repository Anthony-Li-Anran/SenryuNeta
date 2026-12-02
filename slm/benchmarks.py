"""Freeze official CMMLU files and HumorWB masks into a local evaluation artifact."""
import argparse
import csv
import random
from pathlib import Path
from .protocol import read_json,write_json,sha256


def mcq(r,answered=False):
    s=r['Question']+'\n'+'\n'.join(k+'. '+r[k] for k in 'ABCD')+'\n答案：'
    return s+r['Answer']+'\n\n' if answered else s


def build(cmmlu,humor_data,humor_mask,output,seed=42):
    root=Path(cmmlu);rng=random.Random(seed);result={'cmmlu':[],'humorwb':[]}
    files=sorted((root/'test').glob('*.csv'))
    if len(files)!=67:raise ValueError('Expected all 67 CMMLU subjects')
    hashes={}
    for path in files:
        devpath=root/'dev'/path.name
        with path.open(encoding='utf-8-sig',newline='') as f:test=list(csv.DictReader(f))
        with devpath.open(encoding='utf-8-sig',newline='') as f:dev=list(csv.DictReader(f))
        if not dev or len(test)<10:raise ValueError('Missing CMMLU rows')
        # One-shot protocol, fixed before any model score is observed.
        prefix='请回答下面的单项选择题，只选择一个答案。\n\n'+mcq(dev[0],True)
        for i in sorted(rng.sample(range(len(test)),10)):
            r=test[i]
            result['cmmlu'].append({'id':path.stem+':'+str(i),'subject':path.stem,
                'text':mcq(r),'prompt':prefix+mcq(r),'choices':list('ABCD'),'gold':'ABCD'.index(r['Answer'])})
        hashes[str(path)]=sha256(path);hashes[str(devpath)]=sha256(devpath)
    data=read_json(humor_data);masks=read_json(humor_mask)
    if set(masks)!= {'train','dev','test'}:raise ValueError('Unexpected HumorWB split names')
    if any(len(m)!=len(data) or any(type(v) is not bool for v in m) for m in masks.values()):
        raise ValueError('Invalid HumorWB masks')
    if any(sum(int(masks[k][i]) for k in masks)!=1 for i in range(len(data))):
        raise ValueError('HumorWB masks overlap or leave unassigned rows')
    for i,r in enumerate(data):
        if not masks['test'][i]:continue
        if r['humor_level'] not in [0,1]:raise ValueError('Binary humor labels expected; review original paper')
        text=r['text'].strip()
        if not text:raise ValueError('Empty benchmark text; discuss exclusion policy')
        result['humorwb'].append({'id':str(r['weibo_id']),'text':text,
            'prompt':'判断下面文本是否具有幽默性。\nA. 不幽默\nB. 幽默\n文本：'+text+'\n答案：',
            'choices':['A','B'],'gold':int(r['humor_level'])})
    p=Path(output)
    if p.exists():raise FileExistsError('Do not overwrite frozen benchmark')
    write_json(p,result)
    write_json(p.with_suffix('.provenance.json'),{'seed':seed,'cmmlu_shots':1,
        'source_hashes':{**hashes,str(humor_data):sha256(humor_data),str(humor_mask):sha256(humor_mask)},
        'output_sha256':sha256(p),'counts':{k:len(v) for k,v in result.items()},
        'protocol':'CMMLU stratified 670; HumorWB official test, text only'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['cmmlu','humor-data','humor-mask','output']:p.add_argument('--'+key,required=True)
    a=p.parse_args();build(a.cmmlu,a.humor_data,a.humor_mask,a.output)
