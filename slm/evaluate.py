"""One final, locked test evaluation of the validation-selected adapter."""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
from .protocol import read_json, write_json, verify_manifest, sha256, check_deadline
from .train import rows


def improvement_interval(base, adapted, seed=42, repetitions=1000, stratified=False, stratum_key=None):
    import numpy as np
    a, b = base['documents'], adapted['documents']

    key = stratum_key or ('length_stratum' if stratified else None)

    def identity(row):
        return (row['source_id'], row['tokens'], row.get('group_id'), row.get(key))

    if not a or list(map(identity, a)) != list(map(identity, b)):
        raise ValueError('Paired evaluation documents differ')
    groups = {}
    for left, right in zip(a, b):
        group = left.get('group_id', left['source_id'])
        stratum = left[key] if key else ''
        totals = groups.setdefault(group, [stratum, 0., 0.])
        if totals[0] != stratum:
            raise ValueError('A document group crosses bootstrap strata')
        totals[1] += left['loss_sum']
        totals[2] += right['loss_sum']

    strata = defaultdict(list)
    for stratum, left, right in groups.values():
        strata[stratum].append((left, right))
    rng = np.random.default_rng(seed)
    sampled_sums = np.zeros((repetitions, 2))
    for values in strata.values():
        losses = np.array(values)
        indices = rng.integers(0, len(losses), (repetitions, len(losses)))
        sampled_sums += losses[indices].sum(axis=1)
    baseline = sampled_sums[:, 0]
    changes = (baseline - sampled_sums[:, 1]) / baseline
    return [float(v) for v in np.quantile(changes, [.025, .975])]


def acceptance_checks(config, domain, general, domain_ci, general_ci, drops):
    minimum = config.get('domain_ci_minimum')
    return {
        'domain_point_estimate': domain >= config['domain_improvement'],
        'domain_ci_lower': domain_ci[0] > 0 if minimum is None else domain_ci[0] >= minimum,
        'general_degradation': (general_ci[1] if config.get('require_general_ci') else general)
                               <= config['general_degradation'],
        **{name: drop <= config['benchmark_drop'] for name, drop in drops.items()},
    }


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
        names = ['domain', 'general']
        if 'stage_test.jsonl' in m['files']:
            names.append('stage')
        docs={k:rows(data/(k+'_test.jsonl')) for k in names}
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
        repetitions = c.get('bootstrap_repetitions', 1000)
        ci = improvement_interval(b['nll']['domain'], a['nll']['domain'], c['seed'],
                                  repetitions, stratified='domain_short_documents' in c,
                                  stratum_key=c.get('domain_stratum_key'))
        general_improvement_ci = improvement_interval(b['nll']['general'], a['nll']['general'],
                                                       c['seed'], repetitions)
        general_ci = [-general_improvement_ci[1], -general_improvement_ci[0]]
        drops={k:b['benchmarks'][k][metric]-a['benchmarks'][k][metric]
               for k,metric in [('cmmlu','accuracy'),('humorwb','macro_f1')]}
        intervals={k:benchmark_interval(b['benchmarks'][k],a['benchmarks'][k],metric,c['seed'])
                   for k,metric in [('cmmlu','accuracy'),('humorwb','macro_f1')]}
        check_deadline(deadline)
        checks = acceptance_checks(c, r, g, ci, general_ci, drops)
        diagnostics = {}
        if 'stage' in docs:
            left, right = b['nll']['stage'], a['nll']['stage']
            diagnostics['stage_improvement'] = (left['nll'] - right['nll']) / left['nll']
            diagnostics['stage_improvement_ci95'] = improvement_interval(left, right, c['seed'], repetitions,
                                                                          stratified=True)
        if 'chime' in bench:
            left, right = b['benchmarks']['chime'], a['benchmarks']['chime']
            diagnostics['chime_accuracy'] = {'base': left['accuracy'], 'adapted': right['accuracy'],
                                            'change_ci95': benchmark_interval(left, right, 'accuracy', c['seed'])}
        with (out/'comparison.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['dataset', 'metric', 'base', 'adapted', 'adapted_minus_base',
                             'relative_change_ci95_low', 'relative_change_ci95_high',
                             'absolute_change_ci95_low', 'absolute_change_ci95_high'])
            loss_intervals = {'domain': [-ci[1], -ci[0]], 'general': general_ci}
            if 'stage' in docs:
                lo, hi = diagnostics['stage_improvement_ci95']
                loss_intervals['stage'] = [-hi, -lo]
            for split in names:
                for metric in ('nll', 'ppl'):
                    left, right = b['nll'][split][metric], a['nll'][split][metric]
                    bounds = loss_intervals[split] if metric == 'nll' else ['', '']
                    writer.writerow([split, metric, left, right, right-left, *bounds, '', ''])
            for dataset, metric in [('cmmlu','accuracy'), ('humorwb','macro_f1'), ('chime','accuracy')]:
                if dataset in bench:
                    left, right = b['benchmarks'][dataset][metric], a['benchmarks'][dataset][metric]
                    bounds = (intervals[dataset] if dataset in intervals
                              else diagnostics['chime_accuracy']['change_ci95'])
                    writer.writerow([dataset, metric, left, right, right-left, '', '', *bounds])
        write_json(out/'acceptance.json',{'status':'passed' if all(checks.values()) else 'not_passed',
            'domain_improvement':r,'general_degradation':g,'domain_improvement_ci95':ci,
            'general_degradation_ci95':general_ci,'checks':checks,
            'benchmark_drops':drops,'benchmark_change_ci95':intervals, 'diagnostics': diagnostics,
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
