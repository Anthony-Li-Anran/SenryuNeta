"""Build a traceable canonical corpus from official scripts and existing local text."""
import argparse
import json
import re
import zipfile
from pathlib import Path
from .protocol import sha256,write_json


PROMOTION = ('点击', '关注', '包邮', '厂家', '客服', '公众号', '扫码', '在线咨询',
             '立即购买', '欢迎咨询', '报名时间', '考试时间', '小编', '优惠价',
             '联系电话', '拨打电话', '课程设置', '产品价格', '购买链接')


def quality(text, category=None):
    text=text.strip()
    if not 25<=len(text)<=10000 or '\ufffd' in text or '\x00' in text:
        return False
    han=len(re.findall(r'[\u4e00-\u9fff]',text))
    if category=='general' and any(term in text[:250] for term in PROMOTION):
        return False
    return han>=20 and han/len(text)>=.40 and len(set(text))>=15


def convert(crosstalk_dir,dialogue,web,output):
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    counts={};rejected={};sources={}
    with out.open('x',encoding='utf-8') as dest:
        for split in ['train','dev']:
            path=Path(crosstalk_dir)/(split+'_raw.zip')
            sources[str(path)]=sha256(path)
            counts[split]=0;rejected[split]=0
            with zipfile.ZipFile(path) as z:
                for name in sorted(n for n in z.namelist() if n.endswith('.txt')):
                    cfg=name[:-4]+'.cfg'
                    try:
                        metadata=json.loads(z.read(cfg))
                        text=z.read(name).decode('utf-8',errors='strict').strip()
                    except (UnicodeError,KeyError,ValueError):
                        rejected[split]+=1;continue
                    if not metadata.get('source') or not quality(text,'crosstalk'):
                        rejected[split]+=1;continue
                    identifier=split+'/'+Path(name).stem
                    row={'text':text,'source':'FreedomIntelligence/crosstalk-generation',
                         'category':'crosstalk','source_id':identifier,'group_id':identifier,
                         'split_hint':'test' if split=='dev' else 'train',
                         'origin_url':metadata['source'],'origin_title':metadata.get('title',''),
                         'archive_sha256':sources[str(path)]}
                    dest.write(json.dumps(row,ensure_ascii=False)+'\n');counts[split]+=1
        for category,path,origin,limit in [('dialogue',dialogue,'LCCC',10000),
                                            ('general',web,'Ultra-FineWeb',10000)]:
            path=Path(path);sources[str(path)]=sha256(path)
            counts[category]=0;rejected[category]=0
            with path.open(encoding='utf-8') as f:
                for i,line in enumerate(f):
                    if counts[category]>=limit:break
                    try:r=json.loads(line)
                    except ValueError:rejected[category]+=1;continue
                    if category=='general' and r.get('source')!='SkyPile':
                        continue
                    value=r.get('text')
                    text='\n'.join(value) if isinstance(value,list) and all(isinstance(x,str) for x in value) else value
                    if not isinstance(text,str) or not quality(text,category):
                        rejected[category]+=1;continue
                    ident=category+'/'+str(i)
                    dest.write(json.dumps({'text':text,'source':origin,'category':category,
                        'source_id':ident,'group_id':ident,'split_hint':'train',
                        'input_line':i,'input_sha256':sources[str(path)],
                        'original_web_source':r.get('source')},ensure_ascii=False)+'\n')
                    counts[category]+=1
    write_json(str(out)+'.provenance.json',{'output_sha256':sha256(out),'sources':sources,
        'counts':counts,'rejected':rejected,'quality_rule':'UTF-8 strict; 25-10000 characters; >=20 Han; >=40% Han; >=15 unique characters; no replacement/null; general: reject listed promotion phrases in first 250 characters'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['crosstalk-dir','dialogue','web','output']:p.add_argument('--'+key,required=True)
    a=p.parse_args();convert(a.crosstalk_dir,a.dialogue,a.web,a.output)
