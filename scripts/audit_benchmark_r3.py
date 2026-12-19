"""Recompute core R3 metrics from underlying records. Never load an evaluator's predicted hits."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np
from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.chemistry import describe_smiles
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from pddgen.data.drug_blind import read_prepared, members


HISTORY = ROOT/'reports/baseline_suite_v1_audit.json'
OLD = ROOT/'runs/sciplex_v2/predictions'
VIEWS = ROOT/'data/processed/sciplex_views_v2'
CASE = ROOT/'data/processed/hcc_external_v1'
BUCKET = ROOT/'runs/drug_blind_v1'
NAMES = ('four','wide','local','prior')
DESCRIBE = lru_cache(32768)(describe_smiles)


def close(a,b,tolerance=2e-12):
    check(np.isfinite(a) and np.isfinite(b) and abs(a-b)<=tolerance, f'disagreement {a} vs {b}')


def paired(values, control):
    check(values.keys()==control.keys() and len(values)>=10, 'unpaired clusters')
    delta = np.array([values[k]-control[k] for k in sorted(values)])
    rng = np.random.default_rng(301219)
    boot = rng.choice(delta,size=(10000,len(delta))).mean(1)
    return dict(n=len(delta),wins=int((delta>0).sum()),delta=float(delta.mean()),
                interval=np.quantile(boot,[.025,.975]).tolist())


def macro(rows):
    return {key:mean(values) for key,values in rows.items()}


def direct_sci(task, bundle, truth):
    lookup = {q['query_id']:q for q in truth['queries']}
    group = defaultdict(list)
    check(bundle['task']==task and len(bundle['rows'])==len(lookup) and
          {x['query_id'] for x in bundle['rows']}==lookup.keys(), 'changed rows')
    for row in bundle['rows']:
        q = lookup[row['query_id']]
        check(row['seed']==29 and row['status']=='ok', 'wrong seed or failed row')
        if task=='perturbation_prediction':
            actual = np.subtract(q['observed'],q['baseline'])
            prediction = np.subtract(row['response'],q['baseline'])
            score = np.corrcoef(actual,prediction)[0,1]
        else:
            scores = row['scores']
            eligible = [c for c in q['library'] if c['replicate_group']!=q['replicate_group'] and
                        c['parent_id']!=q['parent_id']]
            check(set(scores)=={c['parent_id'] for c in q['library']} and len(eligible)>=5,'library changed')
            order = sorted(eligible,key=lambda x:(-scores[x['parent_id']],x['parent_id']))[:5]
            y = np.array([x['response'] for x in order]);t=np.array(q['target'])
            score = np.mean((y@t)/(np.linalg.norm(y,axis=1)*np.linalg.norm(t)))
        check(np.isfinite(score),'nonfinite primary')
        group[q['scaffold_id']].append(float(score))
    return macro(group)


def raw_counts(attempts):
    check(len(attempts)==128, 'unexpected denominator')
    known, ranked, scaffolds = set(),set(),set()
    valid = calls = scored = 0
    for i,t in enumerate(attempts,1):
        check(t['attempt_id']==i and t['score_calls'] in (0,1), 'changed IDs or costs')
        calls += t['score_calls']
        rec = DESCRIBE(t.get('raw_output'))
        if rec is None:
            check(t['status'] in ('invalid','decode_failed') and 'rank' not in t,'marked invalid as usable')
            continue
        valid += 1
        name = rec['parent_id']
        check((name in known)==(t['status']=='duplicate'), 'incorrect duplicate')
        known.add(name)
        if t['status']=='ok':
            scored += 1
        if 'rank' in t:
            check(t['status']=='ok' and t['rank'] not in ranked, 'duplicate rank')
            ranked.add(t['rank'])
            if rec['scaffold_id']:
                scaffolds.add(rec['scaffold_id'])
    check(ranked==set(range(1,min(scored,5)+1)) and calls<=128,'incomplete selection')
    return dict(attempts=128, valid=valid, unique=len(known), selected=len(ranked), selected_scaffolds=len(scaffolds),
                score_calls=calls, validity=valid/128, valid_unique_yield=len(known)/128, top_k_fill=len(ranked)/5)


def structural(batches, groups, field='attempts'):
    check(len(batches)==len(groups) and len(batches)>0,'missing batch')
    keys = [r.get('query_id',r['seed']) for r in batches]
    check(len(set(keys))==len(keys) and set(keys)==set(groups),'batch mismatch')
    counts = [raw_counts(r[field]) for r in batches]
    cluster = defaultdict(list)
    for q,v in zip(keys,counts,strict=True):
        cluster[groups[q]].append(v['validity'])
    totals = {k:sum(v[k] for v in counts) for k in ('attempts','valid','unique','selected','score_calls')}
    rates = {k:mean(v[k] for v in counts) for k in ('validity','valid_unique_yield','top_k_fill','selected_scaffolds')}
    close(rates['validity'],mean(macro(cluster).values()))
    return {**totals, **rates}, macro(cluster)


def sci(new, replay):
    scores = {}; contrasts = {}; gen = {}
    for task, ctrl in [('perturbation_prediction','no_action'),('phenotype_retrieval','random'),
                       ('conditional_generation','prior'),('population_search','prior')]:
        rec = load(VIEWS/'manifest.json')['tasks'][task]
        truth = load(VIEWS/task/'private/truth.json')
        check(digest(truth)==rec['truth_sha256'],'changed evaluation truth')
        if task in ('perturbation_prediction','phenotype_retrieval'):
            info = load(new/'scores'/task/'M5/summary.json')
            key = info['primary_metric']
            stats = {}
            for name in ('M5','full','ridge',ctrl):
                bundle = load((new if name=='M5' else OLD)/task/(name+'.json'))
                stats[name]=direct_sci(task,bundle,truth)
                if name=='M5':
                    metric=info['results']['model']['strata'][0]['metrics'][key]
                else:
                    old=load(replay/'sci'/task/(ctrl if name=='full' else name)/'summary.json')
                    metric=old['results']['model' if name=='full' else 'reference']['strata'][0]['metrics'][key]
                close(mean(stats[name].values()),metric['estimate'])
                check(len(stats[name])==metric['total_groups']==metric['eligible_groups'],'lost group')
                scores[task+'/'+name]=dict(estimate=metric['estimate'],interval=metric['interval'],
                                            queries=metric['total_queries'],groups=metric['total_groups'])
                if name!='M5':
                    contrasts[task+'/'+name]=paired(stats['M5'],stats[name])
            continue
        groups = {q['query_id']:q['scaffold_id'] for q in truth['queries']}
        results = {}
        refs = ROOT/'runs/baseline_smilesgen_v1'
        base = load(new/task/'prior.json')['rows']
        for arm in [*NAMES,'v1']+(['SmilesGEN'] if task=='conditional_generation' else []):
            if arm=='SmilesGEN':
                batch=load(refs/'predictions.json')
                check(all(batch[k]==rec[k] for k in ('panel_sha256','protocol_sha256','split_ids_sha256')),'different SmilesGEN task')
                expected=load(refs/'summary.json')['model']['metrics']
            else:
                batch=load(OLD/task/'full.json' if arm=='v1' else new/task/(arm+'.json'))
                path=replay/'sci'/task/'prior' if arm=='v1' else new/'scores'/task/('four' if arm=='prior' else arm)
                info=load(path/'summary.json')
                role='reference' if arm=='prior' else 'model'
                check(digest(batch)==info['artifact_sha256']['reference' if role=='reference' else 'predictions'], 'wrong prediction link')
                expected={k:v['estimate'] for k,v in info['results'][role]['strata'][0]['metrics'].items()}
                check(expected[info['primary_metric']] is None,'unexpected available functional endpoint')
                if arm!='v1':
                    for u,v in zip(batch['rows'],base,strict=True):
                        check(u['query_id']==v['query_id'],'order drift')
                        for field in (['attempts','permuted_attempts'] if task=='conditional_generation' else ['attempts']):
                            check([a.get('raw_output') for a in u[field][:32]]==[a.get('raw_output') for a in v[field][:32]],
                                  'changed initial pool')
            values, fractions=structural(batch['rows'],groups)
            for key in ('validity','top_k_fill','selected_scaffolds','valid_unique_yield'):
                close(values[key],expected[key])
            if task=='conditional_generation':
                perm, neg=structural(batch['rows'],groups,'permuted_attempts')
                close(perm['validity'],expected['permuted_validity'])
                values['permuted']=perm
                contrasts[task+'/'+arm+'-swap']=paired(fractions,neg)
            else:
                close(expected['measured_coverage'],0.)
            gen[task+'/'+arm]=values
            results[arm]=fractions
        for name in results:
            if name!='four':
                contrasts[task+'/four-'+name]=paired(results['four'],results[name])
    return scores,contrasts,gen


def case(new,replay):
    public=load(CASE/'public.json'); private=load(CASE/'private.json');meta=load(CASE/'manifest.json')
    check(digest(public)==meta['public'] and digest(private)==meta['private'],'case drift')
    cfg=public['config'];case_pred=load(new/'hcc.json');old=load(ROOT/'runs/hcc_external_v1/predictions.json')
    check(old['scores']==case_pred['scores'] and old['model_sha256']==case_pred['model_sha256'], 'screening changed')
    panel=private['library']; seen=set(private['validation_parents']) | {x['parent_id'] for x in private['training']}
    names=[r['parent_id'] for r in panel]
    check(names==public['library'] and len(set(names))==62,'screen order')
    gps=load(replay/'gps/decisions.json')
    check(gps['public']==meta['public'] and file_hash(replay/'gps_replay/decisions.json')==digest(gps)
          and file_hash(replay/'gps_replay/probabilities.npz')==gps['raw_sha256'],'GPS replay mismatch')
    scores = {'PDDGen':case_pred['scores'],'GPS4Drugs':dict(zip(names,gps['methods']['gps_masked_z'][0]['scores'],strict=True))}
    screen = {}
    for part in ('complete','unseen'):
        y={x['parent_id']:x['selectivity']>=cfg['threshold_log10'] for x in panel
           if part=='complete' or x['parent_id'] not in seen}
        for name,z in scores.items():
            top=sorted(y,key=lambda m:(-z[m],m))[:5]
            pos=[z[k] for k in y if y[k]]; neg=[z[k] for k in y if not y[k]]
            auc=mean(float(a>b)+.5*(a==b) for a in pos for b in neg)
            hits=sum(y[k] for k in top);ef=hits/5*len(y)/len(pos)
            ref=(load(replay/'gps/summary.json')['screening'][part]['gps_masked_z'] if name=='GPS4Drugs'
                 else load(new/'scores/four_hcc.json')['screening'][part]['model'])
            close(ef,ref['enrichment_at_k']);close(hits/5,ref['hit_rate_at_k']);close(auc,ref['sensitivity_auroc'])
            screen[part+'/'+name]=dict(n=len(y),positive=len(pos),hits=hits,ef=ef,auc=auc)
    generation={};seeds=cfg['seeds']
    for arm in [*NAMES,'v1','SmilesGEN']:
        if arm=='SmilesGEN':
            path=ROOT/'runs/baseline_smilesgen_hcc_v1'
            p=load(path/'prediction.json')
            check(p['public']==meta['public'] and p['protocol']==case_pred['protocol'],'different disease task')
            batches=p['batches'];expected=load(path/'summary.json')['generation']['smilesgen']['means']
        else:
            if arm=='v1':
                batches=[dict(seed=s,attempts=old['attempts'][str(s)][0]) for s in seeds]
                expected=load(replay/'hcc.json')['generation']['full']['means']
            else:
                batches=[dict(seed=s,attempts=case_pred['attempts'][str(s)][arm]) for s in seeds]
                arm_pair=load(new/'scores'/(('four' if arm=='prior' else arm)+'_hcc.json'))
                check(arm_pair['screening']==load(replay/'hcc.json')['screening'],'screening result drift')
                expected=arm_pair['generation']['prior' if arm=='prior' else 'full']['means']
                for row in batches:
                    first=[a.get('raw_output') for a in row['attempts'][:32]]
                    check(digest([first])==case_pred['starts'][str(row['seed'])],'changed disease start pool')
        v, seed_rates=structural(batches,{s:s for s in seeds})
        for key in ('validity','valid_unique_yield','selected_scaffolds','top_k_fill'):
            close(v[key],expected[key])
        v['seed_valid']=[round(seed_rates[s]*128) for s in seeds]
        generation[arm]=v
    return screen,generation


def closed(catalog):
    results=load(catalog/'summary.json');lock=load(catalog/'locked.json')
    check(digest(lock)==results['lock'],'wrong catalog lock')
    data,_=read_prepared(ROOT/'data/processed/drug_blind_v1')
    for f in range(5):
        row=load(catalog/f'fold{f}.json');ix=members(data['group'],f)[2]
        check(digest(row)==lock['folds'][f] and file_hash(catalog/f'units{f}.npz')==results['units'][f], 'different fold')
        old=load(BUCKET/f'catalog/fold{f}.json')
        others=load(ROOT/f'runs/baseline_catalog_v1/decisions/fold{f}.json')
        labels=data['treated'][ix]-data['control'][ix]
        y=labels.astype('f8'); y/=np.maximum(1e-15,np.linalg.norm(y,axis=1,keepdims=True))
        qid=row['queries'];names=data['smiles'][ix]
        check(qid==[r['q'] for r in old]==[r['q'] for r in others] and
              row['visits']==[r['arms'][1]['attempts'] for r in old],'different visits')
        with np.load(catalog/f'units{f}.npz',allow_pickle=False) as z:
            check(qid==z['queries'].tolist(), 'query reorder')
            for name,meta in results['results'].items():
                if name=='islands':
                    top=[r['arms'][0]['selected'] for r in old]
                elif name in ('vs_maxmin','tanimoto_gp_ucb'):
                    top=[r['arms'][name]['selected'] for r in others]
                else:
                    top=row['decisions'][name]['top']
                    check(all(len(set(t))==len(t)==3 and set(t)<=set(v) for t,v in zip(top,row['visits'],strict=True)),
                          'unvisited selection')
                cos=(y[qid,None,:]*y[np.asarray(top)]).sum(axis=2)
                counts=[len({DESCRIBE(str(names[i]))['scaffold_id'] for i,v in zip(t,vals) if v>=.1}-{None})
                        for t,vals in zip(top,cos)]
                values=np.column_stack([counts,cos.mean(1)])
                np.testing.assert_allclose(values,z[name],atol=2e-12,rtol=0)
                np.testing.assert_allclose(values.mean(0),meta['folds'][f],atol=2e-12,rtol=0)
    for meta in results['results'].values():
        np.testing.assert_allclose(np.mean(meta['folds'],0),meta['means'],atol=2e-12,rtol=0)
    return results['results']


def audit(args):
    new, replay, catalog = args.new,args.replay,args.catalog
    cfg=load(ROOT/'configs/experiments/search_r3.json')
    index=ROOT/'reports/run_index.json'
    check(file_hash(index)==cfg['v1_index'] and file_hash(HISTORY)=='03889102061679cdcb85c29416ea9b851610753303cae05b8a58298a72690157',
          'different local baselines')
    old=load(HISTORY); pins=load(index)['sha256']
    for table in [pins,old['sha256']]:
        for rel,h in table.items():
            check(file_hash(ROOT/rel)==h,'historical input drift: '+rel)
    check(file_hash(new/'scores/summary.json')==args.score and file_hash(catalog/'summary.json')==args.catalog_score and
          file_hash(new/'locked.json')==load(new/'scores/summary.json')['lock'],'unexpected run')
    locks=load(new/'locked.json')
    for name,h in locks['files'].items():
        check(file_hash(new/name)==h,'changed prediction')
    dpb=load(replay/'dpb.json');forward=dpb['dpb'];ret=load(replay/'dpb_retrieval/summary.json')
    check(forward==old['dpb'] and dpb['summaries']==old['summaries'] and
          ret==load(ROOT/'runs/baseline_dpb_retrieval_v1/summary.json') and
          load(replay/'catalog/summary.json')==load(BUCKET/'catalog_scored/summary.json') and
          load(replay/'sci/primary.json')==load(OLD.parent/'evaluation/primary.json') and
          load(replay/'hcc.json')==load(ROOT/'runs/hcc_external_v1/summary.json'), 'recheck mismatch')
    reloaded=load(replay/'weight_replay.json')
    for arm in ('full','no_action'):
        check(sum(reloaded[f'fold{i}/{arm}']['n'] for i in range(5))==78453 and
              all(x['max_abs_error']==0 for x in reloaded.values()),'incomplete weight replay')
    models={}
    for name in sorted(set(v['name'] for v in forward['folds'])):
        records=[x for x in forward['folds'] if x['name']==name]
        folds=[x['pcc64'] for x in records]
        ref=load(ROOT/f'runs/baseline_dpb_v1/{name}/summary.json')
        check([x['fold'] for x in records]==list(range(5)) and sum(x['n'] for x in records)==78453,'incomplete folds')
        close(mean(folds),ref['native']['pcc_deg_mean']['mean'],2e-6)
        diag=ref['diagnostic'];ranking=ret['methods'].get(name+'__mse')
        if ranking is not None:
            close(ranking['cosine5'],diag['auxiliary_cosine5']['mean'])
        models[name]=dict(pcc=mean(folds),sd=stdev(folds),folds=folds,scale=ref['scale'],
                          within=diag.get('PCC_within',{}).get('mean'),rmse=diag.get('RMSE',{}).get('mean'),
                          retrieval=ranking,paired=ref['pddgen_minus_reference'])
    print('Verified weight replay, 65 folds, and archived benchmark sources',flush=True)
    with rdBase.BlockLogs():
        scores,contrasts,gen=sci(new,replay)
        screen,disease=case(new,replay)
        print('Verified raw attempts, group means and screening ranks',flush=True)
        catalog_rows=closed(catalog)
    paths=[new/'locked.json',new/'scores/summary.json',replay/'dpb.json',replay/'weight_replay.json',
           replay/'dpb_retrieval/summary.json',replay/'sci/primary.json',replay/'hcc.json',replay/'gps/summary.json',
           catalog/'summary.json',catalog/'locked.json',HISTORY,index]
    result=dict(code=file_hash(__file__),inputs={p.resolve().relative_to(ROOT).as_posix():file_hash(p) for p in paths},
                dpb=models,queries=ret['queries'],flagged=forward['flagged'],flags=forward['flag_counts'],
                sci=scores,paired=contrasts,structures=gen,screen=screen,disease=disease,catalog=catalog_rows)
    save(args.out,result)
    print('cross-check',file_hash(args.out))
    for k,v in contrasts.items():
        if k.endswith(('/full','/ridge','four-v1','four-wide','four-swap')):
            print(k, v)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('new','replay','catalog','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    for key in ('score','catalog-score'):
        parser.add_argument('--'+key,required=True)
    audit(parser.parse_args())
