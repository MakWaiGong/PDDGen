"""GPS4Drugs pretrained transfer on the frozen retrospective library only.

Use numeric float buffers at one audited snapshot, never import the old package
or unpickle model objects. Reference: Bin-Chen-Lab/GPS c11668a, GPS4Drugs/code/
{model,apply_RCL,prob2pred,permute_rges,Run_reversal_score}.py. This CPU port
is not a replay of the authors' CUDA RNG or a cell-line matched training run.
"""
import argparse
import io
import pickletools
import struct
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from gps_assets import LINES, RAW, REV, ROOT, inventory
from hcc_reference import CASE, evaluate_screen, locked_inputs
from pddgen.benchmarks.hcc import reversal
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest

DEST=ROOT/'runs/baseline_gps_v1'
MODELS=['47b333a95dd0763b3fff2b5a55ba787baebd7dad0c73843f534fc628a17fe890',
        '6c458f266a75b4a83bb89922e2480b3b10963d9f3d069d1d4440d5efa43ca3be',
        'ea7885482bfc5b15adf870f08ac8659db434c8dd4340ce0607a5934b256f2cfc',
        'ea081aa19d1cabd03c8e4712b160ffba0bac643434ad92c273f2ca8f821d2bd7']
SHAPES=((128,2131),(128,),(32,128),(32,),(3,32),(3,))
METHODS=('gps_masked_z','gps_signature_z','gps_masked_continuous','gps_masked_no_dropout')


def model0(line):
    path=RAW/(line+'.quarantine')
    raw=path.read_bytes()
    import hashlib
    check(hashlib.sha256(raw).hexdigest()==MODELS[LINES.index(line)],'unaudited model')
    # Inspect inert opcodes, never invoke REDUCE/BUILD/NEWOBJ, constructors, loaders or hooks.
    f=io.BytesIO(raw)
    def ops():
        return [(op.name,arg) for op,arg,_ in pickletools.genops(f)]
    for _ in range(3):
        ops()
    graph=ops(); keys=ops()
    ids=[a for op,a in keys if op=='SHORT_BINSTRING' and a.isdecimal()]
    check(len(ids)==len(set(ids)) and len(ids) in (18,24),'storage layout')
    section=graph[graph.index(('SHORT_BINSTRING','model0')):]
    check([v for op,v in section if op=='BINFLOAT']==[.5] and section[-6:-4]==[('BINGET',159),('NEWFALSE',None)],
          'unexpected dropout or top BN')
    keypos=[(i,a) for i,(op,a) in enumerate(section) if op=='SHORT_BINSTRING' and a in ids]
    check(len(keypos)==len(set(a for _,a in keypos))==6,'not six distinct storages')
    buffers={}
    for key in ids:
        size=struct.unpack('<Q',f.read(8))[0]
        check(size in {int(np.prod(s)) for s in SHAPES},'size not in MLP schema')
        buffers[key]=np.frombuffer(f.read(size*4),dtype='<f4',count=size)
    check(f.tell()==len(raw),'trailing bytes')
    layers=[]
    for (position,key),shape in zip(keypos,SHAPES,strict=True):
        strides=(shape[-1],1) if len(shape)==2 else (1,)
        sizes=[a for op,a in section[position:position+22] if op in ('BININT','LONG1','BININT1','BININT2')]
        check(sizes==[int(np.prod(shape)),0,*shape,*strides],'offset or stride drift')
        tensor=buffers[key].reshape(shape).copy()
        check(np.isfinite(tensor).all(),'nonfinite weight')
        layers.append(tensor)
    return layers


def infer_line(fp,go,layers,dropout):
    import torch
    from torch.nn import functional as f
    w1,b1,w2,b2,w3,b3=[torch.from_numpy(v) for v in layers]
    drug=torch.from_numpy(fp); gene=torch.from_numpy(go)
    # Original launch creates three subprocesses per line, each with seed 1.
    splits=len(go)//3
    result=np.empty((len(go),len(fp),3),dtype='f4')
    with warnings.catch_warnings(),torch.no_grad(),torch.random.fork_rng(devices=[]):
        warnings.filterwarnings('ignore',message='dropout2d: Received a 2-D input.*')
        for j in range(len(go)):
            if j in (0,splits,2*splits):
                torch.random.default_generator.manual_seed(1)
            x=torch.cat([drug,gene[j].expand(len(fp),-1)],dim=1)
            for w,b in ((w1,b1),(w2,b2)):
                x=f.leaky_relu(f.linear(x,w,b),negative_slope=.01)
                if dropout:
                    x=f.dropout2d(x,p=.5,training=True)
            result[j]=torch.softmax(f.linear(x,w3,b3),dim=1).numpy()
    check(np.isfinite(result).all() and np.max(abs(result.sum(2)-1))<1e-5,'probability output')
    return result


def numpy_replay(fp,go,layers,torch_values):
    # All 62 records, fixed gene subset; different implementation and precision.
    maxgap=0.
    for i in (0,len(go)//2,len(go)-1):
        x=np.column_stack((fp,np.tile(go[i],(len(fp),1)))).astype('f8')
        for w,b in zip(layers[::2],layers[1::2],strict=True):
            x=x@w.T+b
            if len(b)!=3:
                x=np.where(x>0,x,.01*x)
        x=np.exp(x-x.max(1,keepdims=True));x/=x.sum(1,keepdims=True)
        maxgap=max(maxgap,float(np.abs(x-torch_values[i]).max()))
    check(maxgap<2e-4,'MLP validation failed')
    return maxgap


def profile(library,panel):
    import torch
    from rdkit import Chem,DataStructs
    from rdkit.Chem import rdFingerprintGenerator as gen
    torch.set_num_threads(1)
    calc=gen.GetMorganGenerator(radius=3,fpSize=1024,includeChirality=False)
    fp=np.zeros((len(library),1024),'f4')
    for i,s in enumerate(library):
        mol=Chem.MolFromSmiles(s);check(mol is not None,'invalid public structure')
        DataStructs.ConvertToNumpyArray(calc.GetFingerprint(mol),fp[i])
    locations={g:i for i,g in enumerate(panel)}; nums={}; go_order=None
    storage=np.full((2,4,len(panel),len(fp),3),np.nan,dtype='f8')
    for i,line in enumerate(LINES):
        weights=model0(line)
        g=pd.read_csv(RAW/(line+'.csv'),index_col=0,keep_default_na=False)
        check(g.index.is_unique and set(g.index)<=set(panel) and g.shape[1]==1107,'GO schema')
        go=g.to_numpy(dtype='f4');check(np.isfinite(go).all(),'GO missing')
        names=[locations[s] for s in g.index];order=digest(g.columns.tolist())
        if go_order is None:go_order=order
        check(go_order==order,'GO column order mismatch')
        for branch in (0,1):
            y=infer_line(fp,go,weights,dropout=branch==0)
            storage[branch,i,names]=y
        nums[line]=dict(rows=len(g),numpy_max_delta=numpy_replay(fp,go,weights,y),
                        extracted_sha256=[digest(w.tolist()) for w in weights])
    check(np.isfinite(storage).any(axis=1).all(),'uncovered genes')
    med=np.nanmedian(storage,axis=1)
    return med,dict(lines=nums,torch=torch.__version__,ordered_columns_sha256=go_order)


def call_classes(probabilities):
    check(probabilities.shape[-1]==3 and np.isfinite(probabilities).all(),'bad class probabilities')
    return np.where(probabilities.max(-1)>=.95,probabilities.argmax(-1)-1,0)


def ks(positions,n):
    m=len(positions)
    if m<2:return 0.
    p=np.sort(positions)/n
    j=np.arange(1,m+1)/m
    a=np.max(j-p);b=np.max(p-np.arange(m)/m)
    return float(a if a>b else -b)


def z_rges(calls,desired):
    # Desired sign is the inverted disease direction: descending disease rank = ascending desired rank.
    # The published pipeline reports ascending Z-RGES. Negate once to comply with higher-is-better.
    check(calls.ndim==2 and calls.shape[1]==len(desired) and set(desired)=={-1.,1.},'bad signed panel')
    ranks=rankdata(desired,method='average');n=len(ranks);cache={};rng=np.random.RandomState(10)
    def standardize(mask):
        count=int(mask.sum());m=max(2,min(n-1,count))
        if m not in cache:
            cache[m]=[ks(rng.choice(ranks,size=m,replace=False),n) for _ in range(1500)]
        x=np.array([ks(ranks[mask],n),*cache[m]])
        check(x.std()>1e-12,'degenerate permutation null')
        return (x[0]-x.mean())/x.std()
    z=[float(standardize(row==-1)-standardize(row==1)) for row in calls]
    return z,dict(genes=n,positive_target=int(np.sum(desired==1)),negative_target=int(np.sum(desired==-1)),
                  calls=int(np.count_nonzero(calls)),supported_profiles=int(np.sum(
                  ((calls==1).sum(1)>=2)|((calls==-1).sum(1)>=2))),distinct_scores=len(set(z)))


def readouts(med,common,expanded):
    results={};coverage={}
    for name,(indices,desired),branch in [('gps_masked_z',common,0),('gps_signature_z',expanded,0),
                                         ('gps_masked_no_dropout',common,1)]:
        cls=call_classes(med[branch,indices]).T
        s,coverage[name]=z_rges(cls,np.asarray(desired))
        results[name]=[dict(seed=1,scores=s)]
    indices,desired=common
    score=(med[0,indices,:,2]-med[0,indices,:,0]).T@np.asarray(desired)/len(indices)
    results['gps_masked_continuous']=[dict(seed=1,scores=score.tolist())]
    coverage['gps_masked_continuous']=dict(genes=len(indices),distinct_scores=len(set(score.tolist())))
    return results,coverage


def predict(out):
    check(not out.exists(),'use new destination')
    assets=inventory();check(assets==load(RAW/'receipt.json'),'asset receipt mismatch')
    hashes,public,manifest,_=locked_inputs()
    panel=(RAW/'panel.csv').read_text(encoding='utf8').splitlines()
    check(len(panel)==len(set(panel))==2198,'bad official panel')
    path=ROOT/'data/processed/drug_blind_v1/receipt.json'
    check(file_hash(path)==hashes[path.relative_to(ROOT).as_posix()],'changed v1 panel')
    genes=load(path)['genes'];common={genes[i]:s for i,s in zip(public['indices'],public['target'],strict=True)}
    take=[j for j,g in enumerate(panel) if g in common];desired=[common[panel[j]] for j in take]
    check(len(take)==61 and len(common)==164,'different shared panel')
    expanded=reversal(ROOT/'data/raw/acevedo_msigdb',public['config'],panel)
    check(all(dict(zip(*expanded))[j]==s for j,s in zip(take,desired)),'disease orientation mismatch')
    med,logs=profile(public['library'],panel)
    methods,coverage=readouts(med,(take,desired),expanded)
    out.mkdir(parents=True,exist_ok=False)
    with (out/'probabilities.npz').open('xb') as fp:np.savez(fp,med=med)
    save(out/'decisions.json',dict(code=file_hash(__file__),data=digest(assets),revision=REV,
         public=manifest['public'],raw_sha256=file_hash(out/'probabilities.npz'),
         record=logs,methods=methods,coverage=coverage,common=[take,desired],expanded=expanded,
         protocol='62 frozen inputs; 4 foreign lines, model0, R3 1024-bit Morgan; 3 CPU shards seed=1; '
                  'functional dropout 0.5; median of available lines; 0.95 hard calls; signed midranks; '
                  '1500 sequential null draws seed 10. Extra arms: expanded signature / dropout off / soft direction.'))
    print(file_hash(out/'decisions.json'));print(coverage)


def score(out,expected):
    _,pub,manifest,_=locked_inputs();d=load(out/'decisions.json')
    check(file_hash(out/'decisions.json')==expected==digest(d) and d['code']==file_hash(__file__) and
          d['public']==manifest['public'] and d['data']==digest(inventory()) and set(d['methods'])==set(METHODS),
          'decision commitment changed')
    check(file_hash(out/'probabilities.npz')==d['raw_sha256'],'changed probabilities')
    with np.load(out/'probabilities.npz',allow_pickle=False) as fp:
        check(readouts(fp['med'],d['common'],d['expanded'])==(d['methods'],d['coverage']),'rank replay mismatch')
    labels=load(ROOT/CASE/'private.json');check(digest(labels)==manifest['private'],'changed endpoints')
    result,rankings=evaluate_screen(pub,labels,d['methods'])
    ties={}
    for part,rows in rankings.items():
        ties[part]={}
        for k,arm in rows.items():
            ids=arm[0]['rank_indices'];s=np.asarray(d['methods'][k][0]['scores'])[ids]
            check(np.all(np.diff(s)<=0),'score direction changed')
            matches=np.asarray([labels['library'][i]['selectivity']>=pub['config']['threshold_log10'] for i in ids])
            tied=s==s[4];fixed=s>s[4];slots=5-int(fixed.sum());minimum=int(matches[fixed].sum())
            lo=minimum+max(0,slots-int((~matches[tied]).sum()));hi=minimum+min(slots,int(matches[tied].sum()))
            ties[part][k]=dict(cutoff_size=int(tied.sum()),hits_range=[lo,hi],distinct_scores=len(set(s)))
            if len(set(s))==1 or d['coverage'][k].get('supported_profiles',1)==0:
                # Lexicographic order alone cannot be presented as a prediction.
                result[part][k]={key:None for key in result[part][k]}
    save(out/'rankings.json',rankings)
    summary=dict(screening=result,cutoffs=ties,coverage=d['coverage'],checks=d['record'],
                 protocol=d['protocol'],decision_sha256=expected,rankings_sha256=file_hash(out/'rankings.json'),
                 note='Pretrained cross-line CPU port; training overlap unknown. Only one retrospective aggregate. '
                      'Common genes are a subset of 164; expanded uses a different panel. Not a GPS paper replication.')
    save(out/'summary.json',summary);print(result);print(ties)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['predict','score']);parser.add_argument('--out',type=type(DEST),default=DEST)
    parser.add_argument('--expected');args=parser.parse_args()
    if args.stage=='predict':predict(args.out)
    else:score(args.out,args.expected)
