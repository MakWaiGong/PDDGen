"""Bind the panel crosswalk, generation denominator and budget interaction to v1."""
from collections import Counter
from pathlib import Path
import sys
import h5py
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.benchmarks.drug_blind import cluster_ci
from pddgen.data.artifacts import file_hash,save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check

ROOT=Path(__file__).resolve().parents[1]


def align(left,right):
    for x in (left,right):
        check(len(set(x))==len(x) and all(k and k.startswith('ENSG') for k in x),'unusable or ambiguous gene ID')
    cols={key:i for i,key in enumerate(right)}
    return [(i,cols[key]) for i,key in enumerate(left) if key in cols]


def audit():
    hashes={}
    def pin(rel,expected):
        p=ROOT/rel
        check(file_hash(p)==expected,f'wrong input: {rel}')
        hashes[rel]=expected
        return p
    old=load(pin('reports/run_index.json','ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c'))['sha256']
    def frozen(rel):return load(pin(rel,old[rel]))
    cfg=frozen('configs/experiments/sciplex_scaffold.json');receipt=frozen('data/processed/drug_blind_v1/receipt.json')
    sci=pin('data/raw/zenodo24660655/sciplex_complete_middle_subset.h5ad',cfg['matrix']['sha256'])
    bulk=pin('data/raw/zenodo17182939/l1000_sdst_78453.h5ad',receipt['config']['matrix_sha256'])
    with h5py.File(sci,'r') as a,h5py.File(bulk,'r') as b:
        m=a['var/in_lincs'][:]
        l=a['var/gene_id'].asstr()[:][m].tolist();r=b['var/ensembl_id'].asstr()[:].tolist()
        sym=a['var/index'].asstr()[:][m].tolist();names=b['var/gene_symbol'].asstr()[:].tolist()
    check(l==load(ROOT/'data/processed/sciplex_v1/fit/panel.json') and names==receipt['genes'],'unexpected panel order')
    pairs=align(l,r);check((len(l),len(r),len(pairs))==(977,978,975),'wrong panel')
    left,right=set(l),set(r)
    panel=dict(scope='Exact Ensembl ID intersection only. Not an equivalence of assays. Zero-based indexes.',
               sciplex=len(l),l1000=len(r),common=len(pairs),direct_symbol_overlap=len(set(sym)&set(names)),
               symbol_changes=sum(sym[i]!=names[j] for i,j in pairs),order_preserved=all(k[1]<t[1] for k,t in zip(pairs,pairs[1:])),
               sciplex_columns=[i for i,j in pairs],l1000_columns=[j for i,j in pairs],
               sciplex_unmatched=[i for i,key in enumerate(l) if key not in right],
               l1000_unmatched=[i for i,key in enumerate(r) if key not in left])
    pools={}
    for key in ('population_search','conditional_generation'):
        rows=frozen(f'runs/sciplex_v2/predictions/{key}/full.json')['rows']
        check(len(rows)==28 and all(len(t['attempts'])==128 for t in rows),'changed denominators')
        effort=[sum(t['score_calls'] for t in row['attempts']) for row in rows]
        initial=[sum(t['status']=='ok' for t in row['attempts'][:32]) for row in rows]
        pools[key]=dict(first32_eligible_counts=dict(Counter(map(str,initial))),total_scoring_calls=sum(effort),mean_calls=float(np.mean(effort)))
    res=load(pin('reports/search_budget_v1.json','950a330ad31ace7d3e0ce7912badf28713ba257ca96ab8150d715fa6ed17556b'))
    pin('reports/space_diagnostics_v1.json','34392c51a0e6f8df49ac8dd88036762ab374cf82fbdb2ab98c26bffb110b3db9')
    groups=[];lib_groups=[];coverage=[];folds=[]
    for f in range(5):
        roles=frozen(f'runs/drug_blind_v1/matched_replay/eligible_{f}.json')
        with np.load(pin(f'runs/search_budget_v1/outcome{f}.npz',res['outputs'][f]),allow_pickle=False) as a:
            keep=a['size']>=24
            coverage.extend(24/a['size'][keep])
            libs=np.array([str(lib) for _,lib in roles])[keep]
            m=a['metrics'][keep].mean(1);folds.append(m.mean(0))
            delta=(m[:,2,5,0]-m[:,1,5,0])-(m[:,2,2,0]-m[:,1,2,0])
            groups.append((a['drug'][keep],delta));lib_groups.append((libs,delta))
    arm_order=('random','single','islands','start6_one','start6_three','start6_six')
    for i,arm in enumerate(arm_order):
        for j,k in enumerate((3,6,9,12,18,24)):
            check(np.allclose(np.mean(folds,axis=0)[i,j],res['cohorts']['fixed24']['budgets'][str(k)][arm],
                              rtol=0,atol=1e-12),'wrong re-aggregation')
    extra=dict(n=len(coverage),mean_fraction_visited=float(np.mean(coverage)),
               contrast='(three minus single at 24) minus (three minus single at 9)',
               interaction=float(np.mean([r.mean() for _,r in groups])),query_ci=cluster_ci(groups),pool_ci=cluster_ci(lib_groups))
    for rel in ('scripts/verify_panel_and_budget.py','scripts/check_search_geometry.py','scripts/search_budget_replay.py',
                'tests/test_search_budget_replay.py','src/pddgen/benchmarks/drug_blind.py','data/processed/sciplex_v1/fit/panel.json'):
        hashes[rel]=file_hash(ROOT/rel)
    return dict(panel=panel,open_runs=pools,budget=extra,sha256=hashes)


if __name__=='__main__':
    result=audit();path=ROOT/'reports/panel_and_budget_v1.json'
    if not path.exists():save(path,result)
    check(load(path)==result,'wrong stored audit')
    print('common',result['panel']['common'],'order preserved',result['panel']['order_preserved'])
    print(result['open_runs'],result['budget'],file_hash(path))
