"""Run a tiny CPU rehearsal of training, paired final evaluation and backup."""
import argparse
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .protocol import read_json, sha256, write_json, verify_manifest


def run(retry=False, round3=False):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from .engine import add_lora, evaluate_documents, optimize_group
    from .evaluate import run as evaluate
    from .backup import backup
    from .train import make_scheduler

    torch.set_num_threads(2)
    torch.manual_seed(42)
    name = 'midtrain_round3' if round3 else 'midtrain_retry' if retry else 'midtrain'
    c = read_json(f'configs/{name}.json')
    c.update(sequence_length=16, max_tokens=1000, accumulation_steps=2, eval_steps=1,
             lora_rank=4, lora_alpha=8, training_seconds=300, stage_seconds=600,
             reserve_seconds=30)
    if round3:
        c.update(wsd_decay_steps=2, expected_optimizer_steps=4)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model_dir, data_dir, run_dir = root/'base', root/'data', root/'run'
        for p in [model_dir, data_dir, run_dir]: p.mkdir()
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, max_position_embeddings=64, tie_word_embeddings=True)
        Qwen3ForCausalLM(config).save_pretrained(model_dir)
        vocab = {'<unk>':0, '<eos>':1, 'A':2, 'B':3, 'C':4, 'D':5, '题目':6, '答案':7}
        t = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
        t.pre_tokenizer = pre_tokenizers.Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=t, unk_token='<unk>', eos_token='<eos>',
                               pad_token='<eos>').save_pretrained(model_dir)
        def row(i):
            return {'source_id':str(i), 'group_id':str(i), 'source':'synthetic',
                    'text':'fixture', 'ids':[2,3,4,5,6,7,2,3,4,5,6,1]}
        files={}
        for name, items in [('train',[row(i) for i in range(8)]),
                            ('domain_test',[dict(row(100+i), length_stratum='short' if i%2 else 'long')
                                            for i in range(4)]),
                            ('general_test',[row(200+i) for i in range(4)])]:
            p=data_dir/(name+'.jsonl')
            p.write_text(''.join(json.dumps(x)+'\n' for x in items),encoding='utf-8')
            files[p.name]=sha256(p)
        q=lambda i,choices: {'id':str(i),'subject':'fixture','prompt':'题目 答案 ',
                              'choices':choices,'gold':0}
        write_json(data_dir/'benchmarks.json',{'cmmlu':[q(i,list('ABCD')) for i in range(4)],
                                                  'humorwb':[q(i,list('AB')) for i in range(4)]})
        files['benchmarks.json']=sha256(data_dir/'benchmarks.json')
        write_json(data_dir/'manifest.json',{'config':c,'files':files,'note':'synthetic CPU fixture'})
        base=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True)
        model=add_lora(base,c)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
        scheduler = make_scheduler(opt, c, warmup_steps=1, total_steps=4) if round3 else None
        docs=[row(i) for i in range(4)]
        before=evaluate_documents(model,docs,16)['nll']
        for _ in range(4):
            optimize_group(model,opt,[r['ids'] for r in docs[:2]])
            if scheduler is not None:
                scheduler.step()
        after=evaluate_documents(model,docs,16)['nll']
        if not after<before: raise AssertionError('CPU rehearsal did not train')
        model.save_pretrained(run_dir/'checkpoint-4')
        now=time.time()
        write_json(run_dir/'run.json',{'config':c,'model':str(model_dir),
            'manifest_sha256':sha256(data_dir/'manifest.json'),'stage_deadline':now+300})
        write_json(run_dir/'summary.json',{'status':'awaiting_final_evaluation',
            'checkpoint':'checkpoint-4','checkpoint_files':{
                str(p.relative_to(run_dir)):sha256(p) for p in (run_dir/'checkpoint-4').iterdir() if p.is_file()}})
        def cpu_load(path):
            return AutoModelForCausalLM.from_pretrained(path,local_files_only=True)
        with patch('slm.engine.load_model',side_effect=cpu_load):
            evaluate(SimpleNamespace(data=str(data_dir),run=str(run_dir)))
        acceptance=read_json(run_dir/'acceptance.json')
        if acceptance['status'] not in ('passed','not_passed') or not acceptance['checks']:
            raise AssertionError('Final evaluation failed')
        backup(run_dir,data_dir,root/'backup.tar.gz')
        with __import__('tarfile').open(root/'backup.tar.gz','r:gz') as tar:
            for name in ['run/acceptance.json','run/test_base.json','run/test_adapted.json',
                         'run/checkpoint-4/adapter_config.json','data/manifest.json']:
                if tar.getmember(name).size<=0: raise AssertionError(name)
        verify_manifest(data_dir)
        print(json.dumps({'status':'passed','training_nll_before':before,
            'training_nll_after':after,'acceptance_protocol_status':acceptance['status'],
            'scope':'synthetic CPU rehearsal; no Qwen3-4B quality or 4090 timing claim'}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--retry', action='store_true', help='Exercise the second-run acceptance rules')
    variant.add_argument('--round3', action='store_true', help='Exercise WSD and the third-run acceptance rules')
    args = parser.parse_args()
    run(retry=args.retry, round3=args.round3)
