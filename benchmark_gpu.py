"""在真实训练块上限时测试 batch/累积/重算配置，不保存测试权重。"""
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import torch
from model import build_model
from training_utils import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-seconds',type=float,default=600)
    a=p.parse_args()
    started=time.monotonic()
    data=np.load(a.data_dir/'train.npy',mmap_mode='r')
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    # Only model tensors are needed for the benchmark; don't keep a second optimizer in RAM.
    del state['optimizer']
    temporary_config=a.output.with_suffix('.config.json')
    temporary_config.parent.mkdir(parents=True,exist_ok=True)
    write_json(temporary_config,state['identity']['config'])
    results=[]
    for checkpointing in [False,True]:
        for batch in [1,2,4,8]:
            if time.monotonic()-started>=a.max_seconds:break
            model=optimizer=None
            try:
                model=build_model(temporary_config).cuda()
                model.load_state_dict(state['model'])
                model.train()
                if checkpointing:model.gradient_checkpointing_enable()
                optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
                torch.cuda.reset_peak_memory_stats()
                measured=[]
                for step in range(8):
                    if time.monotonic()-started>=a.max_seconds:break
                    torch.cuda.synchronize();tick=time.monotonic()
                    optimizer.zero_grad(set_to_none=True)
                    for micro in range(8//batch):
                        indices=(np.arange(batch)+step*8+micro*batch)%len(data)
                        ids=torch.from_numpy(np.array(data[indices],dtype=np.int64)).cuda()
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            loss=model(input_ids=ids,labels=ids).loss
                        if not torch.isfinite(loss):raise RuntimeError('Non-finite benchmark loss')
                        (loss/(8//batch)).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step();torch.cuda.synchronize()
                    if step>=2:measured.append(time.monotonic()-tick)
                if measured:
                    peak=torch.cuda.max_memory_allocated()
                    results.append({'batch_size':batch,'accumulation':8//batch,'gradient_checkpointing':checkpointing,
                        'target_tokens_per_second':8*(data.shape[1]-1)/(sum(measured)/len(measured)),
                        'peak_allocated_mib':peak/2**20,'headroom_ok':peak<torch.cuda.get_device_properties(0).total_memory*.85})
            except torch.cuda.OutOfMemoryError:
                results.append({'batch_size':batch,'gradient_checkpointing':checkpointing,'error':'oom'})
            finally:
                loss=ids=None
                del model,optimizer
                gc.collect();torch.cuda.empty_cache()
            write_json(a.output,{'results':results,'elapsed_seconds':time.monotonic()-started})
    good=[r for r in results if r.get('headroom_ok')]
    if not good:raise RuntimeError('No safe benchmark configuration')
    write_json(a.output,{'results':results,'selected':max(good,key=lambda r:r['target_tokens_per_second']),
        'elapsed_seconds':time.monotonic()-started})
    temporary_config.unlink()


if __name__=='__main__':main()
