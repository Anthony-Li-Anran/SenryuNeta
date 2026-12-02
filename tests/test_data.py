import json
import random
import tempfile
import unittest
from pathlib import Path
from slm.prepare import prepare,ALLOWED
from slm.protocol import read_json,write_json,sha256,verify_manifest
from slm.corpus import quality


class Tokenizer:
    eos_token_id=0
    def encode(self,text,add_special_tokens=False):return [ord(c)%99+1 for c in text[:100]]


class DataTests(unittest.TestCase):
    def test_general_promotion_filter(self):
        text='这是一段关于日常生活的中文叙述，记录天气变化和朋友之间的普通谈话。'
        self.assertTrue(quality(text,'general'))
        self.assertFalse(quality('点击关注，'+text,'general'))

    def test_pipeline_preserves_groups_mix_and_determinism(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);rng=random.Random(77);source=p/'source.jsonl'
            rows=[]
            for category,origin in ALLOWED.items():
                for i in range(64):
                    text=''.join(chr(rng.randrange(0x4e00,0x9fa0)) for _ in range(100))
                    rows.append({'text':text,'source':origin,'category':category,'source_id':str(i),'group_id':str(i//2),
                                 'split_hint':'test' if category=='crosstalk' and i>=60 else 'train'})
            source.write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
            bench=p/'bench.json'
            write_json(bench,{'cmmlu':[{'text':'benchmark '+str(i)} for i in range(670)],'humorwb':[{'text':'heldout benchmark'}]})
            audit=p/'audit.json'
            write_json(audit,{'input_sha256':sha256(source),'sources':{k:{'reviewer':'TEST FIXTURE',
                'provenance_evidence':'synthetic fixture','usage_terms':'test','sampled':50,'passed':50} for k in ALLOWED}})
            c={**read_json('configs/midtrain.json'),'max_tokens':2020,'eval_documents':2,
               'eval_token_cap':1000,'sequence_length':16,'accumulation_steps':1}
            prepare(source,bench,audit,Tokenizer(),c,p/'one')
            prepare(source,bench,audit,Tokenizer(),c,p/'two')
            a=verify_manifest(p/'one');b=verify_manifest(p/'two')
            self.assertEqual(a,b)
            self.assertEqual(a['train_tokens'],2020)
            self.assertEqual(a['mix_tokens'],{'crosstalk':1212,'dialogue':404,'general':404})
            groups={}
            for split in ['train','domain_val','domain_test','general_val','general_test']:
                for line in (p/'one'/(split+'.jsonl')).read_text(encoding='utf-8').splitlines():
                    r=json.loads(line);key=(r['source'],r['group_id'])
                    self.assertIn(groups.get(key,split),[split]);groups[key]=split
                    if split.startswith('domain'):self.assertEqual(r['category'],'crosstalk')

    def test_unreviewed_source_cannot_prepare(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'input').write_text('')
            write_json(p/'audit',{'input_sha256':'wrong'})
            with self.assertRaisesRegex(ValueError,'Audit'):
                prepare(p/'input',p/'none',p/'audit',Tokenizer(),{},p/'out')


if __name__=='__main__':unittest.main()
