"""独立评估：按文档输出 NLL，可对相同数据的两个检查点做配对 bootstrap。"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,Qwen3Config,Qwen3ForCausalLM
from training_utils import evaluate,sha256,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sources=p.add_mutually_exclusive_group(required=True)
    sources.add_argument('--checkpoint',type=Path)
    sources.add_argument('--hf-model',type=Path)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--compare',type=Path,help='Earlier evaluation JSON for paired bootstrap')
    p.add_argument('--export-hf',type=Path,help='Export model for lm-evaluation-harness, no tokenizer upload')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    device=torch.device(a.device)
    if a.checkpoint:
        state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        model=Qwen3ForCausalLM(Qwen3Config(**state['identity']['config']))
        model.load_state_dict(state['model']);del state
        identity={'checkpoint_sha256':sha256(a.checkpoint)}
    else:
        model=AutoModelForCausalLM.from_pretrained(a.hf_model,local_files_only=True,torch_dtype=torch.bfloat16)
        identity={'hf_directory':str(a.hf_model),'weight_hashes':{p.name:sha256(p) for p in a.hf_model.glob('*.safetensors')}}
    if a.export_hf:model.save_pretrained(a.export_hf,safe_serialization=True)
    model.to(device)
    manifest=json.loads((a.data_dir/'manifest.json').read_text(encoding='utf-8'))
    result={**identity,'manifest_sha256':sha256(a.data_dir/'manifest.json'),
        'split':a.split,'domains':{}}
    for name,spec in manifest['validation'].items():
        path=a.data_dir/spec['file'].replace('validation_',a.split+'_')
        if sha256(path)!=manifest['files'][path.name]:raise ValueError('Evaluation file checksum mismatch')
        data=torch.load(path,weights_only=True)
        groups={}
        for i,key in enumerate(data['groups']):groups.setdefault(key,[]).append(i)
        docs={}
        for key,indices in groups.items():
            subset={k:data[k][indices] for k in ['input_ids','labels']}
            docs[key]=evaluate(model,subset,device)
        targets=sum(x['targets'] for x in docs.values())
        result['domains'][name]={'weight':spec['weight'],'loss':sum(x['loss']*x['targets'] for x in docs.values())/targets,'documents':docs}
        print(json.dumps({'domain':name,'documents':len(docs),'loss':result['domains'][name]['loss']}),flush=True)
    result['loss']=sum(v['weight']*v['loss'] for v in result['domains'].values())
    if a.compare:
        old=json.loads(a.compare.read_text(encoding='utf-8'))
        if old['manifest_sha256']!=result['manifest_sha256'] or old['split']!=a.split:raise ValueError('Cannot compare different evaluation sets')
        rng=np.random.default_rng(42);deltas=np.zeros(1000)
        for name,domain in result['domains'].items():
            keys=sorted(domain['documents'])
            if keys!=sorted(old['domains'][name]['documents']):raise ValueError('Document identities differ')
            n=len(keys)
            counts=np.array([domain['documents'][k]['targets'] for k in keys])
            diffs=np.array([(domain['documents'][k]['loss']-old['domains'][name]['documents'][k]['loss'])*domain['documents'][k]['targets'] for k in keys])
            domain_deltas=np.zeros(1000)
            for i in range(1000):
                ix=rng.integers(0,n,n)
                domain_deltas[i]=diffs[ix].sum()/counts[ix].sum()
                deltas[i]+=domain['weight']*domain_deltas[i]
            domain['paired_bootstrap']={'delta_nll':domain['loss']-old['domains'][name]['loss'],
                'ci95':np.quantile(domain_deltas,[.025,.975]).tolist()}
        result['paired_bootstrap']={'delta_nll':result['loss']-old['loss'],'ci95':np.quantile(deltas,[.025,.975]).tolist(),
            'interpretation':'Negative delta means improved NLL; this does not establish task competence.'}
    write_json(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='domains'}),flush=True)


if __name__=='__main__':main()
