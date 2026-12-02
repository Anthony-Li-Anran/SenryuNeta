"""Offline miniature Qwen3+LoRA forward/backward/save/reload verification."""
import argparse
import tempfile
from pathlib import Path
from .protocol import read_json,write_json


def run(output):
    import torch
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from peft import PeftModel
    from .engine import add_lora,optimize_group,evaluate_documents
    torch.set_num_threads(2);torch.manual_seed(42)
    c=read_json('configs/midtrain.json')
    tiny=Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,max_position_embeddings=128,tie_word_embeddings=True)
    base=Qwen3ForCausalLM(tiny)
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)
        base.save_pretrained(path/'base')
        model=add_lora(base,{**c,'lora_rank':4,'lora_alpha':8})
        frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
        docs=[{'source_id':str(i),'ids':[1,2,3,4,5,6,7,8,9,10,11,12]} for i in range(2)]
        before=evaluate_documents(model,docs,8)['nll']
        for _ in range(20):optimize_group(model,optimizer,[x['ids'] for x in docs])
        after=evaluate_documents(model,docs,8)['nll']
        assert after<before,(before,after)
        assert all(torch.equal(p,frozen[n]) for n,p in model.named_parameters() if n in frozen)
        model.save_pretrained(path/'adapter')
        loaded=PeftModel.from_pretrained(Qwen3ForCausalLM.from_pretrained(path/'base'),path/'adapter')
        reloaded=evaluate_documents(loaded,docs,8)['nll']
        assert abs(after-reloaded)<1e-6,(after,reloaded)
        report={'status':'passed','steps':20,'loss_before':before,'loss_after':after,
                'reload_loss':reloaded,'frozen_base_unchanged':True,
                'scope':'tiny random CPU model, not a 4B/4090 performance or quality result'}
        write_json(output,report);print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='artifacts/midtrain_smoke.json')
    run(p.parse_args().output)
