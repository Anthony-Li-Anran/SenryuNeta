"""One final, locked test evaluation of the validation-selected adapter."""
import argparse
import time
from pathlib import Path
from .protocol import read_json, write_json, verify_manifest, sha256, check_deadline
from .train import rows


def improvement_interval(base, adapted, seed=42):
    import numpy as np
    a,b=base['documents'],adapted['documents']
    if [(x['source_id'],x['tokens']) for x in a] != [(x['source_id'],x['tokens']) for x in b]:
        raise ValueError('Paired evaluation documents differ')
    rng=np.random.default_rng(seed)
    x=np.array([v['loss_sum'] for v in a]); y=np.array([v['loss_sum'] for v in b])
    values=[]
    for _ in range(1000):
        i=rng.integers(0,len(a),len(a))
        values.append(float((x[i].sum()-y[i].sum())/x[i].sum()))
    return [float(v) for v in np.quantile(values,[.025,.975])]


def benchmark_interval(base,adapted,metric,seed=42):
    import numpy as np
    a,b=base['records'],adapted['records']
    if [(x['id'],x['gold']) for x in a]!=[(x['id'],x['gold']) for x in b]:
        raise ValueError('Benchmark pairs differ')
    gold=np.array([r['gold'] for r in a]);pa=np.array([r['prediction'] for r in a]);pb=np.array([r['prediction'] for r in b])
    classes=range(2 if metric=='macro_f1' else 4)
    def score(g,p):
        if metric=='accuracy':return float(np.mean(g==p))
        vals=[]
        for label in classes:
            tp=np.sum((g==label)&(p==label));fp=np.sum((g!=label)&(p==label));fn=np.sum((g==label)&(p!=label))
            vals.append(float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.)
        return sum(vals)/len(vals)
    rng=np.random.default_rng(seed);values=[]
    for _ in range(1000):
        i=rng.integers(0,len(a),len(a));values.append(score(gold[i],pb[i])-score(gold[i],pa[i]))
    return [float(x) for x in np.quantile(values,[.025,.975])]


def run(args):
    from transformers import AutoTokenizer
    from peft import PeftModel
    from .engine import load_model,evaluate_documents,score_questions
    data,out=Path(args.data),Path(args.run)
    m=verify_manifest(data); run=read_json(out/'run.json'); c=run['config']
    if sha256(data/'manifest.json')!=run['manifest_sha256'] or m['config']!=c:
        raise ValueError('Data/config changed after training')
    if read_json(out/'summary.json')['status']!='awaiting_final_evaluation':
        raise ValueError('No eligible trained checkpoint')
    for path,digest in read_json(out/'summary.json')['checkpoint_files'].items():
        if sha256(out/path)!=digest: raise ValueError('Selected checkpoint changed')
    deadline=run['stage_deadline']-180 # three minutes for backup
    check_deadline(deadline)
    # Exclusive creation prevents repeated testing/checkpoint shopping.
    with (out/'test.lock').open('x') as f: f.write(str(time.time()))
    try:
        tokenizer=AutoTokenizer.from_pretrained(run['model'],local_files_only=True)
        checkpoint=read_json(out/'summary.json')['checkpoint']
        model=PeftModel.from_pretrained(load_model(run['model']),out/checkpoint)
        docs={k:rows(data/(k+'_test.jsonl')) for k in ['domain','general']}
        bench=read_json(data/'benchmarks.json')
        results={}
        for name in ['base','adapted']:
            from contextlib import nullcontext
            with model.disable_adapter() if name=='base' else nullcontext():
                results[name]={'nll':{k:evaluate_documents(model,v,c['sequence_length'],deadline)
                                      for k,v in docs.items()},
                               'benchmarks':{k:score_questions(model,tokenizer,v,deadline) for k,v in bench.items()}}
            write_json(out/('test_'+name+'.json'),results[name])
        b,a=results['base'],results['adapted']
        r=(b['nll']['domain']['nll']-a['nll']['domain']['nll'])/b['nll']['domain']['nll']
        g=(a['nll']['general']['nll']-b['nll']['general']['nll'])/b['nll']['general']['nll']
        ci=improvement_interval(b['nll']['domain'],a['nll']['domain'],c['seed'])
        drops={k:b['benchmarks'][k][metric]-a['benchmarks'][k][metric]
               for k,metric in [('cmmlu','accuracy'),('humorwb','macro_f1')]}
        intervals={k:benchmark_interval(b['benchmarks'][k],a['benchmarks'][k],metric,c['seed'])
                   for k,metric in [('cmmlu','accuracy'),('humorwb','macro_f1')]}
        check_deadline(deadline)
        passed=(r>=c['domain_improvement'] and g<=c['general_degradation'] and
                ci[0]>0 and all(d<=c['benchmark_drop'] for d in drops.values()))
        write_json(out/'acceptance.json',{'status':'passed' if passed else 'not_passed',
            'domain_improvement':r,'general_degradation':g,'domain_improvement_ci95':ci,
            'benchmark_drops':drops,'benchmark_change_ci95':intervals,
            'note':'Project thresholds; no claim of official full-benchmark scores'})
    except Exception as exc:
        write_json(out/'acceptance.json',{'status':'fault','error':repr(exc),
            'next_action':'Discuss recovery; do not remove test.lock automatically'})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--run',required=True)
    run(p.parse_args())


if __name__=='__main__':main()
