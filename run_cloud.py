"""远程单次启动：校验准备状态、限时调优、训练；所有进程共享总时限。"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from training_utils import sha256, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--hours',type=float,default=4.5)
    p.add_argument('--tokens',type=int,default=80_000_000)
    p.add_argument('--skip-benchmark',action='store_true')
    a=p.parse_args()
    if not 0<a.hours<=4.5:p.error('Cloud window must be <=4.5 hours; leave room within the overall 5-hour budget')
    if a.tokens<4096:p.error('Token budget too small')
    if not a.checkpoint.is_file():p.error('Prior checkpoint must already exist on persistent storage')
    review=a.data_dir/'review.json'
    if not review.exists():p.error('Data review is required before renting/starting GPU: see REMOTE_RUN.md')
    approval=json.loads(review.read_text(encoding='utf-8'))
    if approval.get('manifest_sha256')!=sha256(a.data_dir/'manifest.json') or approval.get('ready') is not True:
        p.error('Review does not match the prepared corpus')
    evaluation=a.data_dir/'evaluation'
    required=['baseline_validation.json','knowledge/protocol.json','knowledge/diagnostic.json','knowledge/final.json']
    hashes=approval.get('evaluation_files',{})
    for name in required:
        path=evaluation/name
        if name not in hashes or not path.is_file() or sha256(path)!=hashes[name]:
            p.error(f'Missing or changed frozen evaluation asset: {name}')
    baseline=json.loads((evaluation/'baseline_validation.json').read_text(encoding='utf-8'))
    if baseline.get('checkpoint_sha256')!=sha256(a.checkpoint) or baseline.get('manifest_sha256')!=approval['manifest_sha256']:
        p.error('Baseline must match the exact starting checkpoint and corpus')
    a.output.mkdir(parents=True,exist_ok=True)
    if any(a.output.iterdir()):p.error('Cloud run output must be empty')
    started=time.time();deadline=started+a.hours*3600
    def run(command):
        remaining=deadline-time.time()-900  # reserve 15 minutes for backup/shutdown
        if remaining<=0:raise TimeoutError('Cloud budget exhausted before next operation')
        process=subprocess.Popen([sys.executable,*command])
        try:
            code=process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:process.wait(timeout=120)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            raise TimeoutError('Cloud watchdog stopped work at budget limit')
        if code:raise RuntimeError(f'Command failed with exit code {code}')
    config={'batch_size':1,'accumulation':8,'gradient_checkpointing':True}
    try:
        if not a.skip_benchmark:
            tuning=a.output/'tuning.json'
            run(['benchmark_gpu.py','--data-dir',str(a.data_dir),'--checkpoint',str(a.checkpoint),
                '--output',str(tuning),'--max-seconds','600'])
            config=json.loads(tuning.read_text())['selected']
        run(['train_stage.py','--data-dir',str(a.data_dir),'--init-from',str(a.checkpoint),
            '--output',str(a.output/'training'),'--max-tokens',str(a.tokens),'--schedule-tokens',str(a.tokens),
            '--max-hours','0','--deadline-unix',str(deadline-1500),'--reserve-seconds','120',
            '--batch-size',str(config['batch_size']),'--accumulation',str(config['accumulation']),
            '--gradient-checkpointing' if config['gradient_checkpointing'] else '--no-gradient-checkpointing'])
        # Ten minutes reserved before the separate 15-minute backup/shutdown window.
        best=a.output/'training/best.pt'
        run(['evaluate_checkpoint.py','--checkpoint',str(best),'--data-dir',str(a.data_dir),
            '--output',str(a.output/'final_validation.json'),'--compare',str(evaluation/'baseline_validation.json')])
        run(['evaluate_checkpoint.py','--checkpoint',str(a.checkpoint),'--data-dir',str(a.data_dir),
            '--split','test','--output',str(a.output/'baseline_test.json')])
        run(['evaluate_checkpoint.py','--checkpoint',str(best),'--data-dir',str(a.data_dir),
            '--split','test','--output',str(a.output/'final_test.json'),'--compare',str(a.output/'baseline_test.json')])
        for split in ['diagnostic','final']:
            run(['knowledge_eval.py','score','--checkpoint',str(best),'--protocol',str(evaluation/'knowledge'),
                '--split',split,'--output',str(a.output/f'knowledge_{split}.json')])
        run(['generate.py','--checkpoint',str(best),'--prompts-file','configs/eval_prompts.json',
            '--max-new-tokens','64','--output',str(a.output/'generations.json')])
    finally:
        write_json(a.output/'session.json',{'started_unix':started,'deadline_unix':deadline,'elapsed_seconds':time.time()-started,
            'warning':'Stopping this process DOES NOT stop AutoDL billing. Back up and stop the instance in the console.'})
        print('GPU work finished. Back up checkpoint/metrics and STOP the instance in AutoDL; billing does not stop automatically.',flush=True)


if __name__=='__main__':main()
