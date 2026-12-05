"""Explicit cloud preparation commands; never launches training implicitly."""
import argparse
import math
import random
import time
from pathlib import Path
from .protocol import read_json,write_json,sha256,verify_manifest,check_deadline,require_data_review


def estimate_training_seconds(config, train_tokens, throughput, validation_tokens, eval_rate):
    """Include baseline validation and every scheduled/final validation pass."""
    blocks=math.ceil(train_tokens/config['sequence_length'])
    steps=math.ceil(blocks/config['accumulation_steps'])
    from .train import validation_steps
    evaluations = len(validation_steps(config, steps))
    return 1.25*(train_tokens*config.get('epochs', 1)/throughput
                 +(evaluations+1)*validation_tokens/eval_rate)


def start_window(args):
    c=read_json(args.config);now=time.time()
    started_at=args.started_at if args.started_at is not None else now
    if started_at>now or now-started_at>=c['window_seconds']:
        raise ValueError('Instance start must be in the past and within the approved window')
    p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        import json
        json.dump({'started_at':started_at,'deadline':started_at+c['window_seconds'],
                   'recorded_at':now,'note':'Count from instance boot; process exit does not stop billing'},f)


def download(args):
    import subprocess
    import sys
    c=read_json(args.config);w=read_json(args.window)
    path=Path(args.output)
    deadline=min(w['started_at']+c['stage_seconds'], w['deadline'])-c['reserve_seconds']
    check_deadline(deadline)
    script=("import sys; from huggingface_hub import snapshot_download; "
            "snapshot_download(sys.argv[1],revision=sys.argv[2],local_dir=sys.argv[3],"
            "allow_patterns=['*.json','*.safetensors','*.txt','LICENSE'])")
    subprocess.run([sys.executable,'-c',script,c['model'],c['revision'],str(path)],
                   check=True,timeout=max(.1,deadline-time.time()))
    write_json(path/'download_manifest.json',{'model':c['model'],'revision':c['revision'],
        'files':{p.name:sha256(p) for p in path.iterdir() if p.is_file() and p.name!='download_manifest.json'}})
    # Transfers are not GPU work; timeout does not imply the provider stopped billing.
    check_deadline(deadline)


def preflight(args):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    from .engine import load_model,add_lora,optimize_group,packed_blocks,evaluate_documents,score_questions
    from .train import make_scheduler, rows
    c=read_json(args.config);w=read_json(args.window);data=Path(args.data)
    m=verify_manifest(data)
    if m['config']!=c:raise ValueError('Config differs from data manifest')
    require_data_review(data, m)
    download=read_json(Path(args.model)/'download_manifest.json')
    if download['model']!=c['model'] or download['revision']!=c['revision']:
        raise ValueError('Wrong base model/revision')
    for name,digest in download['files'].items():
        if sha256(Path(args.model)/name)!=digest:raise ValueError('Base file changed: '+name)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    started=time.time()
    train_cutoff=min(w['started_at']+c['stage_seconds'], w['deadline'])-c['reserve_seconds']
    deadline=min(started+900,train_cutoff)
    check_deadline(deadline)
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 CUDA required')
        tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        split_tokens = {}
        splits = ['train','domain_val','domain_test','general_val','general_test']
        if 'stage_test.jsonl' in m['files']:
            splits.append('stage_test')
        for split in splits:
            split_tokens[split] = 0
            for row in rows(data/(split+'.jsonl')):
                check_deadline(deadline)
                # Preparation tokenizes stripped text and preserves the original in the bundle.
                expected=tokenizer.encode(row['text'].strip(),add_special_tokens=False)+[tokenizer.eos_token_id]
                actual=row['ids']
                if split=='train':correct=expected==actual
                elif split.startswith('domain') or split == 'stage_test':correct=expected[-len(actual):]==actual
                else:correct=(expected==actual or expected[:len(actual)-1]+[tokenizer.eos_token_id]==actual)
                if not correct:raise ValueError('Prepared token IDs differ from official base tokenizer')
                split_tokens[split] += len(actual)
        if split_tokens.pop('train') != m['train_tokens']:
            raise ValueError('Frozen training token count differs from manifest')
        if 'evaluation_input_tokens' in m and split_tokens != m['evaluation_input_tokens']:
            raise ValueError('Frozen evaluation token counts differ from manifest')
        bench=read_json(data/'benchmarks.json')
        for tasks in bench.values():
            for q in tasks:
                n=len(tokenizer.encode(q['prompt'],add_special_tokens=False))
                n+=max(len(tokenizer.encode(s,add_special_tokens=False)) for s in q['choices'])
                if n>c['sequence_length']:
                    raise ValueError('Benchmark prompt exceeds 1024; revise protocol before training: '+q['id'])
        model=add_lora(load_model(args.model),c)
        model.config.use_cache=False
        checkpoint_activations = not args.no_gradient_checkpointing
        if checkpoint_activations:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c['learning_rate'])
        blocks=list(packed_blocks(rows(data/'train.jsonl'),c['sequence_length']))
        needed=20*c['accumulation_steps']
        if len(blocks)<needed:raise ValueError('Not enough unique blocks for 20-step smoke')
        updates = math.ceil(len(blocks) / c['accumulation_steps'])
        if updates != m.get('optimizer_steps', c.get('expected_optimizer_steps', updates)):
            raise ValueError('Packed data does not match the frozen optimizer step count')
        scheduler = None
        if c.get('scheduler') == 'wsd':
            warmup = math.ceil(updates * c['warmup_ratio'])
            scheduler = make_scheduler(optimizer, c, c.get('smoke_warmup_steps', warmup), updates)
        train_start=time.time();seen=0
        for i in range(20):
            group=blocks[i*c['accumulation_steps']:(i+1)*c['accumulation_steps']]
            learning_rate = optimizer.param_groups[0]['lr']
            loss=optimize_group(model,optimizer,group,deadline)
            if scheduler is not None:
                scheduler.step()
            seen+=sum(map(len,group))
            print({'smoke_step':i+1,'loss':loss,'learning_rate':learning_rate},flush=True)
        torch.cuda.synchronize();throughput=seen/(time.time()-train_start)
        if not checkpoint_activations:
            free, _ = torch.cuda.mem_get_info()
            if free < 1024**3:
                raise ValueError('Less than 1 GiB free after smoke test without activation checkpointing')
        sample=sorted(rows(data/'domain_val.jsonl'), key=lambda row: len(row['ids']), reverse=True)[:4]
        before=evaluate_documents(model,sample,c['sequence_length'],deadline)['nll']
        model.save_pretrained(out/'smoke_adapter')
        del optimizer,model
        torch.cuda.empty_cache()
        model=PeftModel.from_pretrained(load_model(args.model),out/'smoke_adapter')
        after=evaluate_documents(model,sample,c['sequence_length'],deadline)['nll']
        if abs(before-after)>1e-4:raise ValueError('Reload changed evaluation loss')
        # Profile validation data, never inspect the test loss for scheduling.
        eval_start=time.time()
        val={k:rows(data/(k+'_val.jsonl')) for k in ['domain','general']}
        rng = random.Random(c['seed'])
        samples = [rng.sample(docs, min(10, len(docs))) for docs in val.values()]
        for docs in samples:
            evaluate_documents(model,docs,c['sequence_length'],deadline)
        eval_rate=sum(len(row['ids'])-1 for docs in samples for row in docs)/(time.time()-eval_start)
        # Synthetic prompts probe cost; do not access final benchmark labels/results.
        probes=[{'id':str(i),'prompt':'请判断下面文本是否幽默。\n'+('这是一段用于测速的日常对话。'*40)+'\n答案：',
                 'choices':['A','B','C','D'],'gold':0} for i in range(10)]
        eval_start=time.time();score_questions(model,tokenizer,probes,deadline)
        questions_per_second=10/(time.time()-eval_start)
        # Conservative estimates; actual final evaluation remains deadline bounded.
        test_tokens = sum(tokens for split, tokens in split_tokens.items() if split.endswith('_test'))
        final_estimate=1.5*2*(test_tokens/eval_rate + sum(map(len,bench.values()))/questions_per_second)
        if final_estimate>c['reserve_seconds']-180:
            raise ValueError(f'Estimated final evaluation {final_estimate:.0f}s exceeds reserve; discuss protocol/budget')
        available=max(0,min(c['training_seconds'],train_cutoff-time.time()))
        val_tokens=sum(sum(len(r['ids'])-1 for r in docs) for docs in val.values())
        loop_estimate=estimate_training_seconds(c,m['train_tokens'],throughput,val_tokens,eval_rate)
        if loop_estimate>available:
            raise ValueError(f'Estimated training+validation {loop_estimate:.0f}s exceeds {available:.0f}s; discuss smaller data')
        report={'status':'passed','model_path':str(Path(args.model).resolve()),
            'manifest_sha256':sha256(data/'manifest.json'),'window_started_at':w['started_at'],
            'elapsed_seconds':time.time()-started,'tokens_per_second':throughput,
            'gradient_checkpointing':checkpoint_activations,
            'estimated_training_validation_seconds':loop_estimate,'estimated_final_eval_seconds':final_estimate,
            'reload_nll_delta':abs(before-after),'peak_memory_bytes':torch.cuda.max_memory_allocated()}
        check_deadline(deadline);write_json(out/'readiness.json',report)
    except Exception as exc:
        write_json(out/'readiness.json',{'status':'failed','error':repr(exc)})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['start-window','download','preflight'])
    p.add_argument('--config',default='configs/midtrain.json')
    p.add_argument('--output',required=True)
    p.add_argument('--started-at',type=float,help='Actual instance boot time as Unix epoch seconds')
    p.add_argument('--window');p.add_argument('--model');p.add_argument('--data')
    p.add_argument('--no-gradient-checkpointing', action='store_true',
                   help='Profile training without activation recomputation')
    a=p.parse_args()
    if a.action!='start-window' and not a.window:p.error('--window required')
    if a.action=='preflight' and not (a.model and a.data):p.error('--model and --data required')
    {'start-window':start_window,'download':download,'preflight':preflight}[a.action](a)


if __name__=='__main__':main()
