import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from training_utils import sha256,write_json,lr_ratio,evaluate
from prepare_corpus import clean,fingerprint,heldout_blocks

ROOT=Path(__file__).resolve().parents[1]


class PretrainingTests(unittest.TestCase):
    def test_heldout_padding_and_loss_weighting(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        class Tokenizer:
            eos_token_id=2
            pad_token_id=0
            def encode(self,text,add_special_tokens=False):return list(range(3,3+len(text)))
        data,targets=heldout_blocks([('long','abcdef'),('short','xy')],Tokenizer(),4,100)
        self.assertEqual(targets,8)
        self.assertEqual(data['groups'],['long','long','short'])
        self.assertEqual(int((data['labels'][:,1:]!=-100).sum()),8)
        torch.set_num_threads(1)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=16,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,attention_dropout=0.))
        one=evaluate(model,data,torch.device('cpu'),batch_size=1)
        all_rows=evaluate(model,data,torch.device('cpu'),batch_size=3)
        self.assertEqual(one['targets'],8)
        self.assertAlmostEqual(one['loss'],all_rows['loss'],places=5)

    def test_clean_and_schedule(self):
        text,reason=clean(['今天 我们 一起 下班 去 公园 散步 然后 聊天 吃饭','I like coffee'])
        self.assertIsNone(reason)
        self.assertIn('今天我们',text)
        self.assertIn('I like coffee',text)
        self.assertEqual(fingerprint('今天 下雨'),fingerprint('今天下雨'))
        self.assertEqual(clean('长文本中的乱码\ufffd必须识别并且移除这条数据')[1],'encoding')
        self.assertAlmostEqual(lr_ratio(9,2,10),.1)

    def test_resume_new_stage_and_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';data.mkdir()
            config={'model_type':'qwen3','vocab_size':64,'hidden_size':32,'intermediate_size':64,
                'num_hidden_layers':1,'num_attention_heads':2,'num_key_value_heads':1,'head_dim':16,
                'max_position_embeddings':32,'tie_word_embeddings':True,'attention_dropout':0.,'use_cache':False}
            write_json(root/'model.json',config)
            ids=np.random.default_rng(1).integers(0,64,(32,8),dtype=np.uint32)
            np.save(data/'train.npy',ids)
            torch.save({'input_ids':torch.tensor(ids[:2].astype('int64')),'labels':torch.tensor(ids[:2].astype('int64')),'groups':['a','b']},data/'validation_web.pt')
            manifest={'files':{n:sha256(data/n) for n in ['train.npy','validation_web.pt']},'validation':{'web':{'file':'validation_web.pt','weight':1.}}}
            write_json(data/'manifest.json',manifest)
            common=['--data-dir',str(data),'--model-config',str(root/'model.json'),'--device','cpu',
                '--batch-size','1','--accumulation','1','--schedule-tokens','32','--max-hours','0','--save-tokens','8']
            def run(name,tokens,*extras,ok=True):
                cmd=[sys.executable,str(ROOT/'train_stage.py'),*common,'--output',str(root/name),'--max-tokens',str(tokens),*extras]
                result=subprocess.run(cmd,cwd=ROOT,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},capture_output=True,text=True)
                self.assertEqual(result.returncode==0,ok,result.stdout+result.stderr)
                if ok:return torch.load(root/name/'checkpoint.pt',weights_only=True)
            continuous=run('full',32)
            run('split',16)
            resumed=run('split',32,'--resume',str(root/'split/checkpoint.pt'))
            for key,tensor in continuous['model'].items():self.assertTrue(torch.equal(tensor,resumed['model'][key]),key)
            stage=run('next',8,'--init-from',str(root/'full/checkpoint.pt'))
            self.assertEqual(stage['step'],1)
            self.assertEqual(stage['cursor'],1)
            self.assertEqual(stage['parent']['step'],4)
            stopped=run('time',32,'--max-hours','0.000001','--reserve-seconds','0')
            self.assertEqual(stopped['step'],0)
            self.assertEqual(json.loads((root/'time/timing.json').read_text())['stop_reason'],'time_budget')
            run('mismatch',32,'--resume',str(root/'full/checkpoint.pt'),'--lr','0.02',ok=False)


if __name__=='__main__':unittest.main()
