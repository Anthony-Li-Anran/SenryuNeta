"""One bounded Mid-train run; does not download, test, restart or extend budgets."""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from .protocol import (read_json, write_json, sha256, verify_manifest, StopPolicy,
                       check_deadline, require_data_review)


def rows(path):
    with open(path,encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def validation_steps(config, steps_per_epoch):
    epochs = config.get('epochs', 1)
    return (set(range(config['eval_steps'], steps_per_epoch * epochs + 1, config['eval_steps']))
            | set(range(steps_per_epoch, steps_per_epoch * epochs + 1, steps_per_epoch)))


def update_groups(blocks, config):
    order = list(range(len(blocks)))
    rng = random.Random(config['seed'])
    width = config['accumulation_steps']
    for epoch in range(1, config.get('epochs', 1) + 1):
        if epoch > 1:
            rng.shuffle(order)
        for offset in range(0, len(order), width):
            yield epoch, [blocks[index] for index in order[offset:offset + width]]


def make_scheduler(optimizer, config, warmup_steps, total_steps):
    from transformers.optimization import get_cosine_schedule_with_warmup, get_wsd_schedule

    name = config.get('scheduler', 'cosine')
    if name == 'cosine':
        return get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    if name == 'wsd':
        decay_steps = (config['wsd_decay_steps'] if 'wsd_decay_steps' in config
                       else math.ceil(total_steps * config['wsd_decay_ratio']))
        stable_steps = total_steps - warmup_steps - decay_steps
        if decay_steps <= 0 or stable_steps <= 0:
            raise ValueError('WSD requires positive stable and decay phases')
        return get_wsd_schedule(optimizer, num_warmup_steps=warmup_steps,
                                num_stable_steps=stable_steps, num_decay_steps=decay_steps,
                                warmup_type='linear', decay_type='cosine', min_lr_ratio=0.)
    raise ValueError(f'Unknown learning rate scheduler: {name}')


def run(args):
    import torch
    from .engine import load_model, add_lora, packed_blocks, evaluate_documents, optimize_group
    c = read_json(args.config)
    data = Path(args.data)
    manifest = verify_manifest(data)
    if manifest['config'] != c:
        raise ValueError('Preparation and training configs differ')
    require_data_review(data, manifest)
    window = read_json(args.window)
    stage_deadline = min(window['started_at']+c['stage_seconds'],window['deadline'])
    train_deadline = min(time.time()+c['training_seconds'],stage_deadline-c['reserve_seconds'])
    check_deadline(train_deadline)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Formal run requires BF16 CUDA GPU')
    readiness = read_json(args.readiness)
    if (readiness.get('status') != 'passed' or readiness.get('model_path') != str(Path(args.model).resolve())
            or readiness.get('manifest_sha256') != sha256(data/'manifest.json')
            or readiness.get('window_started_at') != window['started_at']):
        raise ValueError('Matching current-window cloud preflight report required')
    if readiness['estimated_training_validation_seconds'] > train_deadline-time.time():
        raise TimeoutError('Preflight estimate no longer fits the training window')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    write_json(out/'run.json', {'config':c,'manifest_sha256':sha256(data/'manifest.json'),
        'started_at':started,'train_deadline':train_deadline,'stage_deadline':stage_deadline,
        'model':str(Path(args.model).resolve()),'status':'running'})
    write_json(out/'preflight.json', readiness)
    write_json(out/'cloud_window.json', window)
    random.seed(c['seed']); torch.manual_seed(c['seed'])
    step, seen, best, reason = 0, 0, float('inf'), 'token_or_epoch_limit'
    try:
        model = load_model(args.model)
        val = {k:rows(data/(k+'_val.jsonl')) for k in ['domain','general']}
        baseline = {k:evaluate_documents(model,v,c['sequence_length'],train_deadline) for k,v in val.items()}
        write_json(out/'baseline_validation.json',baseline)
        model = add_lora(model,c)
        model.config.use_cache = False
        if readiness.get('gradient_checkpointing', True):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        blocks = list(packed_blocks(rows(data/'train.jsonl'),c['sequence_length']))
        if sum(len(b) for b in blocks) > c['max_tokens']:
            raise ValueError('Token budget exceeded')
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=c['learning_rate'],weight_decay=c['weight_decay'])
        steps_per_epoch = math.ceil(len(blocks)/c['accumulation_steps'])
        if steps_per_epoch != manifest.get('optimizer_steps', c.get('expected_optimizer_steps', steps_per_epoch)):
            raise ValueError('Packed data does not match the frozen optimizer step count')
        nsteps = steps_per_epoch * c.get('epochs', 1)
        evaluations = validation_steps(c, steps_per_epoch)
        warmup = math.ceil(nsteps*c['warmup_ratio'])
        scheduler = make_scheduler(optimizer, c, warmup, nsteps)
        policy = StopPolicy(c,baseline['domain']['nll'],baseline['general']['nll'])
        columns = ('step', 'epoch', 'tokens', 'loss', 'learning_rate', 'elapsed_seconds',
                   'update_seconds', 'tokens_per_second', 'gradient_norm', 'gpu_allocated_bytes',
                   'gpu_reserved_bytes', 'domain_nll', 'general_nll', 'domain_ppl',
                   'general_ppl', 'validation_seconds', 'R', 'G', 'eligible', 'stop', 'saved_checkpoint')
        for epoch, group in update_groups(blocks, c):
            learning_rate = optimizer.param_groups[0]['lr']
            update_start = time.perf_counter()
            entry = {}
            loss = optimize_group(model, optimizer, group, train_deadline, metrics=entry)
            scheduler.step()
            step += 1
            update_tokens = sum(map(len, group))
            seen += update_tokens
            update_seconds = time.perf_counter() - update_start
            entry.update(step=step, epoch=epoch, tokens=seen, loss=loss, learning_rate=learning_rate,
                         elapsed_seconds=time.time()-started, update_seconds=update_seconds,
                         tokens_per_second=update_tokens/update_seconds,
                         gpu_allocated_bytes=torch.cuda.memory_allocated(),
                         gpu_reserved_bytes=torch.cuda.memory_reserved())
            if step in evaluations:
                validation_start = time.perf_counter()
                metrics = {k:evaluate_documents(model,v,c['sequence_length'],train_deadline) for k,v in val.items()}
                decision = policy.observe(metrics['domain']['nll'],metrics['general']['nll'],step)
                entry.update({'validation':{k:v['nll'] for k,v in metrics.items()},**decision})
                entry['validation_seconds'] = time.perf_counter() - validation_start
                for split, result in metrics.items():
                    for metric in ('nll', 'ppl'):
                        entry[f'{split}_{metric}'] = result[metric]
                if decision['eligible'] and metrics['domain']['nll']<best:
                    best = metrics['domain']['nll']
                    checkpoint='checkpoint-'+str(step)
                    model.save_pretrained(out/checkpoint)
                    write_json(out/'selection.json',{'step':step,'tokens':seen,'checkpoint':checkpoint,**decision})
                    entry['saved_checkpoint'] = checkpoint
                if step>=warmup and decision['stop']:
                    reason = decision['stop']
            with (out/'metrics.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(entry)+'\n')
            with (out/'metrics.csv').open('a', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, columns, extrasaction='ignore')
                if step == 1:
                    writer.writeheader()
                writer.writerow(entry)
            print(json.dumps(entry),flush=True)
            if reason != 'token_or_epoch_limit':
                break
        status = 'awaiting_final_evaluation' if (out/'selection.json').exists() else 'not_passed'
    except TimeoutError:
        reason = 'time_limit'
        status = 'awaiting_final_evaluation' if (out/'selection.json').exists() else 'not_passed'
    except Exception as exc:
        write_json(out/'failure.json',{'error':repr(exc),'step':step,'tokens':seen})
        raise
    finally:
        selected=read_json(out/'selection.json')['checkpoint'] if (out/'selection.json').exists() else None
        write_json(out/'summary.json',{'status':locals().get('status','fault'),
            'stop_reason':reason,'steps':step,'tokens':seen,'elapsed_seconds':time.time()-started,
            'peak_memory_bytes':torch.cuda.max_memory_allocated(),
            'peak_reserved_memory_bytes':torch.cuda.max_memory_reserved(),
            'checkpoint':selected,
            'checkpoint_files':{str(p.relative_to(out)):sha256(p) for p in (out/selected).glob('*') if p.is_file()} if selected else {}})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['model','data','window','readiness','output']:
        p.add_argument('--'+key,required=True)
    p.add_argument('--config',default='configs/midtrain.json')
    run(p.parse_args())


if __name__=='__main__': main()
