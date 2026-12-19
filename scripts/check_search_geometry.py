"""Independent score check and descriptive offline neighborhood/validity diagnostics."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, rdBase
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import search_budget_replay as probe
import catalog_reference as cat
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from pddgen.evaluation.chemistry import describe_smiles
from pddgen.training.drug_blind import WideContext, encode, runtime

ROOT=probe.ROOT
LOCK='c746cd3def3501c9bc3bbdf6833369df90a1bed4f0ea9d4fad9597605161d174'
SCORE='950a330ad31ace7d3e0ce7912badf28713ba257ca96ab8150d715fa6ed17556b'


def validity(index):
    rel='runs/sciplex_v2/predictions/conditional_generation/full.json'
    check(file_hash(ROOT/rel)==index[rel], 'changed original generation trace')
    hist=Counter(); by_batch=[Counter() for _ in range(4)]
    cfg=Chem.SmilesParserParams();cfg.parseName=False;cfg.allowCXSMILES=False;cfg.sanitize=False
    for row in load(ROOT/rel)['rows']:
        check(len(row['attempts'])==128, 'wrong budget')
        for i,item in enumerate(row['attempts']):
            raw=item.get('raw_output');status=item['status']
            if raw is None:
                reason='no_output';check(status=='decode_failed','omitted raw output')
            elif status!='invalid':
                check(status in ('ok','duplicate') and describe_smiles(raw) is not None,'bad valid item')
                reason=status
            else:
                check(describe_smiles(raw) is None,'incorrect invalid decision')
                if '.' in raw or ' ' in raw:reason='excluded_format'
                else:
                    m=Chem.MolFromSmiles(raw,cfg)
                    if m is None:reason='cannot_parse'
                    elif int(Chem.SanitizeMol(m,catchErrors=True))!=0:reason='sanitization'
                    else:reason='other_project_rules'
            hist[reason]+=1;by_batch[i//32][reason]+=1
    check(sum(hist.values())==3584 and hist['ok']==218 and hist['duplicate']==140,'original tally mismatch')
    return dict(steps=hist,rounds=by_batch,rule='Project exclusions first; unsanitized parsing, then sanitization. No output cannot be subdivided.')


def ranks(a):
    n=len(a);off=~np.eye(n,dtype=bool)
    r=rankdata(a[off].reshape(n,n-1),axis=1,method='average')-n/2
    check(np.isfinite(r).all() and np.all(np.linalg.norm(r,axis=1)>0),'constant neighborhood')
    return r/np.linalg.norm(r,axis=1)[:,None]


def affinity(a,b):
    return float((ranks(a)*ranks(b)).sum(1).mean())


def geometry(data,cfg,ix,kernels,f,frozen):
    path=cat.RUN/f'fold{f}/full/best.pt'
    check(file_hash(path)==frozen[path.relative_to(ROOT).as_posix()],'wrong checkpoint')
    model=WideContext(cfg)
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
    ids=sorted(set(i for lib in kernels for i in lib))
    enc=encode(model.molecule.eval(),data['smiles'][ix[ids]],'cpu').numpy()
    code=dict(zip(ids,enc,strict=True));rows=[]
    for lib,morgan in kernels.items():
        pos=ix[list(lib)];control=data['control'][pos]
        check(np.all(control==control[0]) and len(set(data['drugs'][pos]))==len(lib),'incompatible neighborhood')
        z=np.stack([code[i] for i in lib]);latent=-cdist(z,z,'sqeuclidean')
        y=(data['treated'][pos]-control).astype('f8'); y/=np.linalg.norm(y,axis=1)[:,None]
        measured=y@y.T
        row=dict(vae_vs_structure=affinity(latent,morgan),structure_vs_response=affinity(morgan,measured),
                 vae_vs_response=affinity(latent,measured))
        for tag,sim in [('vae',latent),('structure',morgan)]:
            # Split a tied nearest-neighbor cutoff fractionally rather than choosing an arbitrary tie.
            a=sim.copy();np.fill_diagonal(a,-np.inf);best=a==a.max(1,keepdims=True)
            score=(measured*best).sum(1)/best.sum(1)
            uniform=(measured.sum(1)-measured.diagonal())/(len(lib)-1)
            row[tag+'_nearest_gain']=float((score-uniform).mean())
        rows.append(row)
    return dict(unique_libraries=len(rows),anchors=sum(len(k) for k in kernels),
                means={key:float(np.mean([r[key] for r in rows])) for key in rows[0]})


def inspect_fold(f,data,ix,roles,scaffolds,lock,report):
    choices=probe.RUN/f'fold{f}.npz';scored=probe.RUN/f'outcome{f}.npz'
    check(file_hash(choices)==lock['folds'][f]['sha'] and file_hash(scored)==report['outputs'][f] and
          digest(roles)==lock['folds'][f]['roles'],'changed selections')
    y=(data['treated'][ix]-data['control'][ix]).astype('f8');y/=np.linalg.norm(y,axis=1)[:,None]
    with np.load(choices,allow_pickle=False) as a,np.load(scored,allow_pickle=False) as b:
        paths,top,alltop=a['paths'],a['choices'],a['exhaustive'];record=b['metrics'];totals=b['full']
    counts=0
    for j,(q,lib) in enumerate(roles):
        order={i:k for k,i in enumerate(lib)};cos=y[lib]@y[q]
        groups={v:i+1 for i,v in enumerate(sorted(set(scaffolds[p] for p in lib if scaffolds[p])))}
        hits=np.array([groups.get(scaffolds[p],0) if c>=0.10 else 0 for p,c in zip(lib,cos,strict=True)])
        def hit_count(arr):
            return np.minimum(3,sum((arr==k).any(-1).astype(int) for k in range(1,len(groups)+1)))
        pos=np.array([order[i] for i in alltop[j]])
        check(np.allclose([hit_count(hits[pos]),cos[pos].mean(),hit_count(hits)],totals[j],atol=1e-12,rtol=0),'full score')
        n=6 if len(lib)>=24 else 3
        selected=np.vectorize(order.__getitem__)(top[j,:,:,:n])
        looked=np.vectorize(order.__getitem__)(paths[j,:,:,:probe.BUDGETS[n-1]])
        rec=record[j,:,:,:n]
        check(np.allclose(cos[selected].mean(-1),rec[:,:,:,1],atol=1e-12,rtol=0),'cosine')
        check(np.array_equal(hit_count(hits[selected]),rec[:,:,:,0]),'hit count')
        for k,limit in enumerate(probe.BUDGETS[:n]):
            check(np.array_equal(hit_count(hits[looked[:,:,:limit]]),rec[:,:,k,2]),'ceiling')
        counts+=rec[:,:,:,0].size
    return counts


if __name__=='__main__':
    frozen=cat.check_frozen();lock=probe.commitment(LOCK)
    check(file_hash(probe.REPORT)==SCORE,'wrong report');report=load(probe.REPORT)
    check(file_hash(ROOT/'scripts/catalog_reference.py')==load(probe.PARENT)['sha256']['scripts/catalog_reference.py'],'changed structural routine')
    data,cfg,_=cat.closed_inputs();runtime('cpu',cfg['training_seed']);count=0;folds=[]
    with rdBase.BlockLogs():
        g=validity(frozen);print(g,flush=True)
        for f in range(5):
            ix,roles,scaffold,kernels=cat.fold_views(data,f)
            count+=inspect_fold(f,data,ix,roles,scaffold,lock,report)
            folds.append(geometry(data,cfg,ix,kernels,f,frozen))
            print('verified',f,folds[-1],flush=True)
    check(count==(4058+2614)*30*3,'coverage discrepancy')
    summary=dict(definition='Leave one out within each distinct shared-control library. Spearman rank agreement across remaining neighbors; '
                 'mean across anchors, then libraries then folds. Morgan Tanimoto vs negative VAE squared distance vs observed cosine. '
                 'Nearest gain relative to same-anchor uniform neighbor; ties averaged. Descriptive, not blind retrieval or mechanism.',
                 means={k:float(np.mean([r['means'][k] for r in folds])) for k in folds[0]['means']},
                 folds=folds,validity=g,code=file_hash(__file__),lock=LOCK,report=SCORE,checked_selections=count,full_checked=4058)
    dest=ROOT/'reports/space_diagnostics_v1.json';save(dest,summary)
    print('verified',count,summary['means'],file_hash(dest))
