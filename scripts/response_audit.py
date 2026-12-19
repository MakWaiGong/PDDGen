"""Read-only cross-checks and one exclusive summary of the completed development stages."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.data.artifacts import file_hash,save,source_hash
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check,digest
from pddgen.training.response_function import inputs,locked,OLD
from pddgen.training.response_generation import generation_code
from response_retrieval import tasks


def decompose(rows,queries,orders,scores):
    """Check the top-k numbers and split the MSE change into energy and dot-product terms."""
    panel={(r['parent_id'],r['context_id']):np.asarray(r['observed'])-r['baseline']
           for r in rows if r['replicate']=='rep2'}
    values=defaultdict(lambda:defaultdict(list))
    for j,q in enumerate(queries):
        mode='panel' if len(q['contexts'])>1 else 'single'
        y=np.asarray([v[-1] for v in q['features']]); x=np.asarray([[panel[m,c] for c in q['contexts']] for m in q['library']])
        norm=(x*x).mean((1,2)); dot=-2*(x*y).mean((1,2)); yy=(y*y).mean()
        sim=np.sum(x*y,2)/(np.linalg.norm(x,axis=2)*np.linalg.norm(y,axis=1))
        matrix=np.column_stack((norm+dot+yy,sim.mean(1),norm-norm.mean(),dot-dot.mean()))
        for name,ranking in orders.items():
            order=ranking[j];check(sorted(order)==list(range(len(x))),'not a permutation')
            values[mode,name.split('_')[0]][q['group']].append(matrix[order[:5]].mean(0))
    result={}
    for (mode,arm),groups in values.items():
        terms=np.mean([np.mean(z,axis=0) for z in groups.values()],axis=0)
        saved=scores[mode]['scores'][arm]
        np.testing.assert_allclose([*terms[:2],sum(terms[2:])],
            [saved['mse']['value'],saved['cosine']['value'],saved['mse']['minus_random']],atol=1e-13)
        result.setdefault(mode,{})[arm]=dict(delta_energy=terms[2],delta_negative_twice_dot=terms[3])
    return result


def audit(out,expected,gen_expected):
    plan,lock=locked(out,expected);cfg,old,_,val,_=inputs()
    scores=load(out/'scores.json'); check(scores['training_lock']==expected and
        scores['code']==source_hash('benchmarks/response_function.py'),'unmatched response scores')
    check(set(scores['results'])==set(lock['results']), 'missing responses')
    for key,row in lock['results'].items():
        check(row['prediction']==file_hash(out/(key+'.npz')),'unmatched prediction')
        if 'model' in row:check(row['model']==file_hash(out/(key+'.pt')),'unmatched model')
    check(file_hash(out/'warmup.pt')==lock['warmup'],'warmup changed')
    warm=OLD/'full/warmup.jsonl'
    check(file_hash(warm)==load(OLD/'full/run.json')['warmup_sha256'],'unmatched original warmup')
    with warm.open(encoding='utf-8') as f:
        observed=[[v['step'],v['rec'],v['kl']] for v in map(json.loads,f)]
    check(len(observed)==len(lock['warmup_log']),'incomplete warmup log')
    warm_error=float(np.max(np.abs(np.asarray(observed)-lock['warmup_log'])))
    gen=out/'generation';g=load(gen/'locked.json');gp=load(gen/'plan.json');gs=load(gen/'scores.json')
    check(file_hash(gen/'locked.json')==gs['generation_lock']==gen_expected and gp['base']==expected and
          file_hash(gen/'plan.json')==g['plan'] and gp['code']==generation_code() and
          file_hash(gen/'prior.pt')==g['prior'] and gs['scoring_code']==source_hash('benchmarks/response_generation.py'),
          'incorrect generation bindings')
    ranked={}; leaders={};attempts=0;calls=0
    for arm,n in gp['arms']:
        trial=[]
        for seed in gp['cfg']['seeds']:
            path=gen/f'{arm}_{seed}.jsonl'
            check(file_hash(path)==g['logs'][path.name]['sha256'],'unmatched candidate log')
            with path.open(encoding='utf-8') as f:trial.extend(map(json.loads,f))
        check(len(trial)==gp['n']*len(gp['cfg']['seeds']),'wrong query count')
        a=gs['arms'][arm];ranked[arm]=sum('rank' in t for r in trial for t in r['attempts'])
        check(a['attempts']==sum(len(r['attempts']) for r in trial) and
              a['unique']==sum(len({t['parent'] for t in r['attempts'] if 'parent' in t}) for r in trial),
              'wrong number of unique parents or attempts')
        attempts+=a['attempts'];calls+=sum('rmse' in t for r in trial for t in r['attempts'])
        if n:leaders[arm]=np.mean([[t['leader_count'] for t in r['rounds']] for r in trial],axis=0).tolist()
    check(attempts==gs['attempts']==gp['budget'] and calls==gs['verified_predictions'],'wrong denominators')
    supplement=out/'supplement';sp=load(supplement/'plan.json');ss=load(supplement/'scores.json')
    check(file_hash(supplement/'plan.json')==ss['protocol'] and sp['code']==file_hash(Path(__file__).with_name('response_supplement.py'))
          and sp['base']==expected and sp['generation']==gen_expected,'unmatched supplement')
    for name,v in ss['by_seed'].items():
        check(v['log']==file_hash(supplement/f'v1_{name}.json'),'unmatched original decoder log')
    ret=out/'retrieval';rs=load(ret/'scores.json');rl=load(ret/'locked.json');rp=load(ret/'plan.json')
    check(rs['lock']==file_hash(ret/'locked.json') and rl['plan']==file_hash(ret/'plan.json') and
          rl['ranks']==file_hash(ret/'orders.json') and rp['fit']==expected and
          rp['code']==file_hash(Path(__file__).with_name('response_retrieval.py')),'unmatched retrieval')
    qs=tasks(val);orders=load(ret/'orders.json')
    check(digest(qs)==rp['queries'] and set(orders)==set(lock['results'])-{'M1','M1_old'},'retrieval mismatch')
    terms=decompose(val,qs,orders,rs)
    evidence={str(f.relative_to(out)):file_hash(f) for f in [out/'scores.json',gen/'scores.json',
              supplement/'scores.json',ret/'scores.json',out/'regression.log']}
    result=dict(locks=[expected,gen_expected],evidence=evidence,code=file_hash(__file__),ranked=ranked,
                total_ranked=sum(ranked.values()),leaders=leaders,attempts=attempts,calls=calls,
                warmup_trace_max_error=warm_error,retrieval_terms=terms)
    save(out/'audit.json',result)
    print('ranked',ranked,'total',sum(ranked.values()),'leaders',leaders)
    print('retrieval terms',terms);print('audit',file_hash(out/'audit.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected',required=True);p.add_argument('--generation-lock',required=True)
    args=p.parse_args();audit(args.out,args.expected,args.generation_lock)
