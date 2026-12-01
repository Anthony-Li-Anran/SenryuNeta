"""文件校验、学习率与含 padding 的分领域验证。"""
import hashlib
import json
import math
from pathlib import Path
import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def lr_ratio(step, warmup, decay):
    if not decay:
        return 1.
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1., (step - warmup) / max(1, decay - warmup - 1))
    return .1 + .9 * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def evaluate(model, data, device, batch_size=1, max_blocks=None):
    model.eval()
    ids_all = data['input_ids'] if isinstance(data, dict) else data
    labels = data.get('labels', ids_all) if isinstance(data, dict) else ids_all
    n = min(len(ids_all), max_blocks) if max_blocks else len(ids_all)
    total, targets = 0., 0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        lab_cpu = labels[start:end]
        count = int((lab_cpu[:, 1:] != -100).sum())
        if not count:
            continue
        # Right padding has no causal effect on earlier tokens; trim it before GPU work.
        width = int((lab_cpu != -100).nonzero()[:, 1].max()) + 1
        ids, lab = ids_all[start:end, :width].to(device), lab_cpu[:, :width].to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            loss = model(input_ids=ids, labels=lab).loss
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite validation loss')
        total += loss.item() * count
        targets += count
    model.train()
    if not targets:
        raise ValueError('Empty validation targets')
    return {'loss': total / targets, 'ppl': math.exp(min(50, total / targets)), 'targets': targets}
