"""正式预训练入口。train.py 保留原试跑接口；本入口支持新阶段和精确恢复。"""
import argparse
import json
import math
import signal
import time
from pathlib import Path
import numpy as np
import torch
from model import DEFAULT_CONFIG, build_model
from training_utils import evaluate, lr_ratio, sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model-config', type=Path, default=DEFAULT_CONFIG)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--resume', type=Path)
    modes.add_argument('--init-from', type=Path)
    p.add_argument('--reset-optimizer', action='store_true')
    p.add_argument('--max-tokens', type=int, default=80_000_000)
    p.add_argument('--max-hours', type=float, default=4.5)
    p.add_argument('--reserve-seconds', type=float, default=120)
    p.add_argument('--deadline-unix', type=float, default=0, help='Shared cloud-session deadline, including initialization')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--schedule-tokens', type=int, default=80_000_000)
    p.add_argument('--warmup-ratio', type=float, default=.02)
    p.add_argument('--eval-tokens', type=int, default=10_000_000)
    p.add_argument('--quick-eval-tokens', type=int, default=1_000_000)
    p.add_argument('--save-tokens', type=int, default=5_000_000)
    p.add_argument('--eval-batch-size', type=int, default=1)
    p.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--fused-optimizer', action='store_true')
    p.add_argument('--max-epochs', type=float, default=2)
    p.add_argument('--low-gain-patience', type=int, default=0)
    p.add_argument('--min-relative-gain', type=float, default=.005)
    p.add_argument('--max-domain-regression', type=float, default=0, help='0: diagnostic only until calibrated')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if min(a.max_tokens, a.schedule_tokens, a.eval_tokens, a.save_tokens, a.batch_size, a.accumulation, a.eval_batch_size) < 1 or a.lr <= 0 or a.max_epochs <= 0:
        p.error('Invalid positive budget/batch/schedule values')
    if min(a.max_hours, a.reserve_seconds, a.quick_eval_tokens, a.low_gain_patience, a.min_relative_gain, a.max_domain_regression) < 0 or not 0 <= a.warmup_ratio < 1:
        p.error('Invalid limits')
    if a.resume and a.reset_optimizer:
        p.error('Use --init-from to reset optimizer')
    if a.resume and a.resume.resolve().parent != a.output.resolve():
        p.error('Resume in the original output directory to preserve best checkpoint and history')
    device = torch.device(a.device)
    if device.type == 'cuda' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        p.error('CUDA BF16 required')
    if a.fused_optimizer and device.type != 'cuda':
        p.error('Fused AdamW requires CUDA')
    a.output.mkdir(parents=True, exist_ok=True)
    if not a.resume and any(a.output.iterdir()):
        p.error('New stages require an empty output directory')
    config = json.loads(a.model_config.read_text(encoding='utf-8'))
    manifest = json.loads((a.data_dir/'manifest.json').read_text(encoding='utf-8'))
    data = np.load(a.data_dir/'train.npy', mmap_mode='r')
    if data.ndim != 2 or not len(data) or not 2 <= data.shape[1] <= config['max_position_embeddings']:
        raise ValueError('Invalid training shape')
    for start in range(0, len(data), 8192):
        if data[start:start+8192].min() < 0 or data[start:start+8192].max() >= config['vocab_size']:
            raise ValueError('Token outside vocabulary')
    for filename, digest in manifest['files'].items():
        if sha256(a.data_dir/filename) != digest:
            raise ValueError(f'Hash mismatch: {filename}')
    specs = manifest['validation']
    if not specs or any(s['weight'] <= 0 for s in specs.values()) or not math.isclose(sum(s['weight'] for s in specs.values()), 1., abs_tol=1e-6):
        raise ValueError('Invalid validation weights')
    validation = {k: torch.load(a.data_dir/v['file'], weights_only=True) for k,v in specs.items()}
    seq = data.shape[1]
    rows = a.batch_size * a.accumulation
    step_tokens = rows * seq
    steps, decay = a.max_tokens // step_tokens, max(1, a.schedule_tokens // step_tokens)
    warmup = int(decay * a.warmup_ratio)
    if steps < 1:
        p.error('Budget too small for one update')
    identity = {'config': config, 'manifest_sha256': sha256(a.data_dir/'manifest.json'),
        'batch_size': a.batch_size, 'accumulation': a.accumulation, 'lr': a.lr,
        'schedule_tokens': a.schedule_tokens, 'warmup_ratio': a.warmup_ratio, 'seed': a.seed,
        'gradient_checkpointing': a.gradient_checkpointing, 'fused_optimizer': a.fused_optimizer,
        'eval_tokens': a.eval_tokens, 'max_epochs': a.max_epochs, 'low_gain_patience': a.low_gain_patience,
        'min_relative_gain': a.min_relative_gain, 'max_domain_regression': a.max_domain_regression}
    torch.manual_seed(a.seed)
    model = build_model(a.model_config).to(device)
    if a.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01, fused=a.fused_optimizer)
    step, cursor, prior = 0, 0, 0.
    best, previous, low_gain, baseline, parent = float('inf'), None, 0, {}, None
    if a.resume or a.init_from:
        path = a.resume or a.init_from
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['identity']['config'] != config:
            raise ValueError('Checkpoint model configuration mismatch')
        model.load_state_dict(state['model'])
        if not a.reset_optimizer:
            optimizer.load_state_dict(state['optimizer'])
        parent = {'sha256': sha256(path), 'step': state['step']}
        if a.resume:
            if state['identity'] != identity:
                raise ValueError('Resume identity mismatch; use --init-from for a new stage')
            step, cursor, prior = state['step'], state['cursor'], state['elapsed_seconds']
            best, previous, low_gain = state['best'], state['previous'], state['low_gain']
            baseline, parent = state['baseline'], state['parent']
            torch.set_rng_state(state['cpu_rng'])
            if device.type == 'cuda':
                torch.cuda.set_rng_state(state['cuda_rng'])
        del state
    write_json(a.output/'run_config.json', {'arguments': {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}, 'identity':identity, 'parent':parent})
    interrupted = False
    def on_signal(signum, frame):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    started = time.monotonic()
    def elapsed():
        return prior + time.monotonic() - started
    def expired():
        return bool((a.deadline_unix and time.time() >= a.deadline_unix-a.reserve_seconds) or
                    (a.max_hours and elapsed() >= max(0, a.max_hours*3600-a.reserve_seconds)))
    def save(name='checkpoint.pt'):
        state = {'model':model.state_dict(), 'optimizer':optimizer.state_dict(), 'identity':identity,
            'step':step, 'cursor':cursor, 'input_tokens':cursor*seq, 'elapsed_seconds':elapsed(),
            'cpu_rng':torch.get_rng_state(), 'cuda_rng':torch.cuda.get_rng_state() if device.type=='cuda' else None,
            'best':best, 'previous':previous, 'low_gain':low_gain, 'baseline':baseline, 'parent':parent}
        dest = a.output/name
        temp = dest.with_suffix('.tmp')
        torch.save(state,temp)
        temp.replace(dest)
    def assess(quick=False):
        nonlocal best,previous,low_gain,baseline
        result = {k:evaluate(model,v,device,a.eval_batch_size,32 if quick else None) for k,v in validation.items()}
        score = sum(specs[k]['weight']*v['loss'] for k,v in result.items())
        row = {'step':step,'input_tokens':cursor*seq,'quick':quick,'loss':score,'domains':result}
        with (a.output/'validation_history.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        if quick:
            return None
        if not baseline:
            baseline = {k:v['loss'] for k,v in result.items()}
        regression = a.max_domain_regression>0 and any(v['loss']>baseline[k]*(1+a.max_domain_regression) for k,v in result.items())
        if previous is not None:
            low_gain = low_gain+1 if (previous-score)/previous<a.min_relative_gain else 0
        previous = score
        if score < best and not regression:
            best = score
            save('best.pt')
        write_json(a.output/'validation.json',row)
        return 'domain_regression' if regression else ('low_gain_review' if a.low_gain_patience and low_gain>=a.low_gain_patience else None)
    def crossed(interval):
        return interval and cursor*seq//interval > (cursor-rows)*seq//interval
    reason, last_eval = 'token_budget', None
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats()
    model.train()
    if step==0 and not expired():
        assess()
        last_eval=step
    try:
        while step<steps:
            if interrupted or expired():
                reason='signal' if interrupted else 'time_budget'
                break
            if cursor+rows>int(len(data)*a.max_epochs):
                reason='data_repetition_limit'
                break
            for group in optimizer.param_groups:
                group['lr']=a.lr*lr_ratio(step,warmup,decay)
            if device.type=='cuda':torch.cuda.synchronize()
            tick=time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss_sum=0.
            for micro in range(a.accumulation):
                indices=(np.arange(a.batch_size)+cursor+micro*a.batch_size)%len(data)
                ids=torch.from_numpy(np.array(data[indices],dtype=np.int64)).to(device)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    loss=model(input_ids=ids,labels=ids).loss
                if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
                (loss/a.accumulation).backward()
                loss_sum+=loss.item()/a.accumulation
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            step+=1
            cursor+=rows
            if device.type=='cuda':torch.cuda.synchronize()
            entry={'step':step,'train_loss':loss_sum,'lr':optimizer.param_groups[0]['lr'],'grad_norm':float(grad),
                'input_tokens':cursor*seq,'prediction_tokens':cursor*(seq-1),'elapsed_seconds':elapsed(),
                'target_tokens_per_second':rows*(seq-1)/max(time.monotonic()-tick,1e-9),
                'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0}
            with (a.output/'metrics.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(entry)+'\n')
            print(json.dumps(entry),flush=True)
            if crossed(a.save_tokens):save()
            if not expired() and not interrupted:
                if crossed(a.eval_tokens):
                    halt=assess()
                    last_eval=step
                    if halt:
                        reason=halt
                        break
                elif crossed(a.quick_eval_tokens):assess(True)
        if not expired() and not interrupted and last_eval!=step:assess()
        save()
    except (RuntimeError,ValueError) as error:
        write_json(a.output/'failure.json',{'step':step,'error':str(error)})
        raise
    write_json(a.output/'timing.json',{'final_step':step,'input_tokens':cursor*seq,'elapsed_seconds':elapsed(),
        'stop_reason':reason,'best_validation_loss':best if math.isfinite(best) else None})
    print(f'Stopped: {reason}',flush=True)


if __name__=='__main__':main()
