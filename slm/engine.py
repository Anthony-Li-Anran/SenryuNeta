"""Qwen architecture is supplied by Transformers; PEFT owns LoRA layers."""
import math
import time
import torch
import torch.nn.functional as F
from .protocol import check_deadline


def load_model(path, trainable=True):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')


def add_lora(model, c):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(task_type='CAUSAL_LM',
        r=c['lora_rank'], lora_alpha=c['lora_alpha'], lora_dropout=c['lora_dropout'],
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))


def packed_blocks(documents, length):
    # EOS is in each document. Retain the final short block; no second epoch.
    buffer = []
    for doc in documents:
        buffer.extend(doc['ids'])
        while len(buffer) >= length:
            yield buffer[:length]
            buffer = buffer[length:]
    if len(buffer) > 1:
        yield buffer


@torch.inference_mode()
def evaluate_documents(model, documents, length, deadline=float('inf')):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    results = []
    try:
        for doc in documents:
            total, count = 0., 0
            ids = doc['ids']
            # One token overlap makes each next-token target counted exactly once.
            for start in range(0, len(ids)-1, length-1):
                check_deadline(deadline)
                x = torch.tensor([ids[start:start+length]], device=device)
                loss = model(input_ids=x, labels=x, use_cache=False).loss
                n = x.shape[1]-1
                total += float(loss)*n
                count += n
            if not count or not math.isfinite(total):
                raise ValueError('Invalid evaluation document/loss')
            results.append({'source_id':doc['source_id'], 'loss_sum':total, 'tokens':count,
                            **{key:doc[key] for key in ('group_id','length_stratum') if key in doc}})
        nll=sum(x['loss_sum'] for x in results)/sum(x['tokens'] for x in results)
        return {'nll':nll,'ppl':math.exp(nll),'documents':results}
    finally:
        model.train(was_training)


def optimize_group(model, optimizer, group, deadline=float('inf')):
    """Normalize by actual target tokens, including a partial final update."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    tokens = sum(len(x)-1 for x in group)
    device = next(model.parameters()).device
    total = 0.
    for ids in group:
        check_deadline(deadline)
        x = torch.tensor([ids], device=device)
        loss = model(input_ids=x, labels=x, use_cache=False).loss
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        (loss*((len(ids)-1)/tokens)).backward()
        total += float(loss.detach())*(len(ids)-1)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return total/tokens


@torch.inference_mode()
def score_questions(model, tokenizer, questions, deadline=float('inf')):
    """Score fixed answer continuations; no generated-answer parsing or position bias fixups."""
    model.eval()
    device = next(model.parameters()).device
    records = []
    for q in questions:
        check_deadline(deadline)
        prefix = tokenizer.encode(q['prompt'], add_special_tokens=False)
        suffixes = [tokenizer.encode(x, add_special_tokens=False) for x in q['choices']]
        if not prefix or any(not x for x in suffixes) or len(prefix)+max(map(len,suffixes)) > 1024:
            raise ValueError('Benchmark prompt exceeds frozen 1024-token protocol')
        seqs = [prefix+s for s in suffixes]
        width = max(map(len,seqs))
        x = torch.full((len(seqs),width), tokenizer.eos_token_id, device=device, dtype=torch.long)
        mask = torch.zeros_like(x)
        for i,s in enumerate(seqs):
            x[i,:len(s)] = torch.tensor(s,device=device)
            mask[i,:len(s)] = 1
        logits = model(input_ids=x,attention_mask=mask,use_cache=False).logits
        scores = []
        for i,s in enumerate(suffixes):
            # Full continuation log probability, not length-normalized.
            l = logits[i,len(prefix)-1:len(prefix)+len(s)-1].float()
            scores.append(-float(F.cross_entropy(l,torch.tensor(s,device=device),reduction='sum')))
        prediction = max(range(len(scores)), key=scores.__getitem__)
        records.append({'id':q['id'],'subject':q.get('subject','humor'),
                        'gold':q['gold'],'prediction':prediction,'scores':scores})
    return classification_metrics(records, len(questions[0]['choices']))


def classification_metrics(records, classes):
    accuracy = sum(r['gold']==r['prediction'] for r in records)/len(records)
    f1 = []
    for c in range(classes):
        tp = sum(r['gold']==c and r['prediction']==c for r in records)
        fp = sum(r['gold']!=c and r['prediction']==c for r in records)
        fn = sum(r['gold']==c and r['prediction']!=c for r in records)
        f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    subjects = sorted({r['subject'] for r in records})
    return {'accuracy':accuracy,'macro_f1':sum(f1)/classes,'records':records,
            'subjects':{s:sum(r['gold']==r['prediction'] for r in records if r['subject']==s)/
                        sum(r['subject']==s for r in records) for s in subjects}}
