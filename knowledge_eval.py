"""固定 CMMLU 小规模诊断协议；单 token 候选概率评分，不是完整榜单成绩。"""
import argparse
import csv
import json
import math
import random
import subprocess
import numpy as np
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from training_utils import sha256, write_json


def prompt(row):
    return row['Question'].strip()+'\n'+'\n'.join(f'{c}. {row[c]}' for c in 'ABCD')+'\n答案：'


def wilson(correct, total):
    z=1.959963984540054; p=correct/total
    center=(p+z*z/(2*total))/(1+z*z/total)
    radius=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return [center-radius,center+radius]


def balanced_summary(predictions):
    counts=Counter(x['gold'] for x in predictions)
    rng=np.random.default_rng(42); boot=np.zeros(1000); recalls=[]
    for choice in 'ABCD':
        values=np.array([float(x['correct']) for x in predictions if x['gold']==choice])
        if not len(values):raise ValueError('Missing answer class')
        recalls.append(float(values.mean()))
        for i in range(1000):boot[i]+=rng.choice(values,size=len(values),replace=True).mean()/4
    return {'gold_distribution':dict(counts),'majority_baseline':max(counts.values())/len(predictions),
        'balanced_accuracy':sum(recalls)/4,'balanced_bootstrap95':np.quantile(boot,[.025,.975]).tolist()}


def prepare(a, tokenizer):
    a.output.mkdir(parents=True,exist_ok=True)
    if any(a.output.iterdir()):raise ValueError('Use an empty protocol directory')
    revision=subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()
    files={}; excluded=[]; counts={}; exclusions=[]
    for split,folder in [('diagnostic','dev'),('final','test')]:
        selected=[]
        for path in sorted((a.source/'data'/folder).glob('*.csv')):
            files[str(path.relative_to(a.source))]=sha256(path)
            with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            random.Random(42).shuffle(rows)
            eligible=[]
            for row in rows:
                text=prompt(row)
                ids=tokenizer.encode(text,add_special_tokens=False)
                if len(ids)>511:
                    excluded.append({'split':split,'subject':path.stem,'reason':'context_over_511'})
                    continue
                if row['Answer'] not in 'ABCD':raise ValueError('Invalid answer')
                eligible.append({'id':path.stem+':'+sha256_text(text),'subject':path.stem,
                    'prompt':text,'answer':row['Answer'],'tokens':len(ids)})
                if len(eligible)==5:break
            for item in eligible:
                exclusions.append({'text':item['prompt']})
                exclusions.append({'text':item['prompt'].split('\nA. ')[0]})
            selected.extend(eligible)
        if len({x['subject'] for x in selected})!=67:raise ValueError('Missing subjects')
        write_json(a.output/(split+'.json'),selected)
        counts[split]=len(selected)
    with (a.output/'exclude.jsonl').open('w',encoding='utf-8') as f:
        for item in exclusions:f.write(json.dumps(item,ensure_ascii=False)+'\n')
    write_json(a.output/'protocol.json',{'source':'https://github.com/haonan-li/CMMLU',
        'revision':revision,'source_hashes':files,'counts':counts,'excluded_for_context':excluded,
        'files':{p.name:sha256(p) for p in a.output.iterdir() if p.is_file()},
        'tokenizer_sha256':sha256(a.tokenizer/'tokenizer.json'),'seed':42,'few_shot':0,
        'template':'Question + A/B/C/D options + 答案：; lm-evaluation-harness CMMLU choice template',
        'scoring':'argmax next-token logits over A/B/C/D; no chat template, no BOS, no truncation',
        'limit':'Project diagnostic subset, not a full CMMLU leaderboard score. Final split untouched until acceptance.'})
    print(json.dumps(counts),flush=True)


def sha256_text(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


@torch.no_grad()
def score(a, tokenizer):
    protocol=json.loads((a.protocol/'protocol.json').read_text(encoding='utf-8'))
    if sha256(a.tokenizer/'tokenizer.json')!=protocol['tokenizer_sha256']:raise ValueError('Tokenizer mismatch')
    path=a.protocol/(a.split+'.json')
    if sha256(path)!=protocol['files'][path.name]:raise ValueError('Question hash mismatch')
    rows=json.loads(path.read_text(encoding='utf-8'))
    if a.checkpoint:
        state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        model=Qwen3ForCausalLM(Qwen3Config(**state['identity']['config']))
        model.load_state_dict(state['model']);del state
        model_id={'checkpoint_sha256':sha256(a.checkpoint)}
    else:
        model=AutoModelForCausalLM.from_pretrained(a.hf_model,local_files_only=True,torch_dtype=torch.bfloat16)
        model_id={'hf_directory':str(a.hf_model),'weight_hashes':{p.name:sha256(p) for p in a.hf_model.glob('*.safetensors')}}
    model.cuda().eval()
    choices=[tokenizer.encode(c,add_special_tokens=False) for c in 'ABCD']
    if any(len(x)!=1 for x in choices):raise ValueError('Only verified single-token candidates supported')
    predictions=[]
    for row in rows:
        ids=tokenizer.encode(row['prompt'],add_special_tokens=False)
        for char,choice in zip('ABCD',choices):
            if tokenizer.encode(row['prompt']+char,add_special_tokens=False)!=ids+choice:
                raise ValueError('Candidate boundary changed tokenization')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(input_ids=torch.tensor([ids],device='cuda'),logits_to_keep=1).logits[0,-1]
        values=logits[[x[0] for x in choices]].float().cpu().tolist()
        prediction='ABCD'[max(range(4),key=values.__getitem__)]
        predictions.append({'id':row['id'],'subject':row['subject'],'gold':row['answer'],
            'prediction':prediction,'correct':prediction==row['answer'],'candidate_logits':values})
        if len(predictions)%50==0:print(f'Evaluated {len(predictions)}/{len(rows)}',flush=True)
    correct=sum(x['correct'] for x in predictions)
    subjects={s:sum(x['correct'] for x in predictions if x['subject']==s)/sum(x['subject']==s for x in predictions) for s in sorted({x['subject'] for x in predictions})}
    result={'protocol_sha256':sha256(a.protocol/'protocol.json'),'split':a.split,**model_id,
        'correct':correct,'count':len(rows),'accuracy':correct/len(rows),'wilson95':wilson(correct,len(rows)),
        'macro_accuracy':sum(subjects.values())/len(subjects),'subjects':subjects,
        'prediction_distribution':dict(Counter(x['prediction'] for x in predictions)),
        **balanced_summary(predictions),'predictions':predictions}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['predictions','subjects']}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','score'])
    p.add_argument('--source',type=Path,default=Path('artifacts/cmmlu-source'))
    p.add_argument('--tokenizer',type=Path,default=Path('artifacts/tokenizer'))
    p.add_argument('--protocol',type=Path,default=Path('Data/processed/knowledge'))
    p.add_argument('--output',type=Path,required=True)
    m=p.add_mutually_exclusive_group();m.add_argument('--checkpoint',type=Path);m.add_argument('--hf-model',type=Path)
    p.add_argument('--split',choices=['diagnostic','final'],default='diagnostic')
    a=p.parse_args()
    if a.mode=='score' and not (a.checkpoint or a.hf_model):p.error('Specify a model')
    tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    prepare(a,tokenizer) if a.mode=='prepare' else score(a,tokenizer)


if __name__=='__main__':main()
