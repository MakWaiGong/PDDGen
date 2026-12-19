"""Single aggregate HCC signature: external case study, NOT a patient-level benchmark.

Preparation masks all sensitivity values. Scoring reuses the offline unit-level
scorers but never fabricates donor IDs or a calibrated response evaluator.
"""
from collections import defaultdict
import math
import re
from statistics import mean, median

import numpy as np

from ..data.artifacts import file_hash, save, source_hash
from ..data.drug_blind import members
from ..evaluation import bindings, digest
from ..evaluation.chemistry import describe_smiles, rdkit_version
from ..evaluation.cli import load
from ..evaluation.disease_screening import DiseaseScreening
from ..evaluation.generation import Generation
from ..evaluation.metrics import Score
from ..evaluation.validation import check


class StructuralLedger(Generation):
    """Structure-only evaluation with no imputed response or donor."""
    def validate_query(self, q, panel):
        check(q == {'query_id':'aggregate'} and len(panel)>0, 'only one aggregate case supported')


def reversal(folder, config, genes):
    signed = {}
    for key,count in [('UP',972),('DN',540)]:
        path = folder / (key+'.html')
        check(file_hash(path)==config['signature_sha256'][key], 'changed MSigDB file')
        members_ = set(re.findall("title='view Ensembl entry for gene symbol'>([^<]+)</a>",
                                  path.read_text(encoding='utf-8')))
        check(len(members_)==count, 'incomplete signature')
        signed[key] = members_
    keep = signed['UP'] ^ signed['DN']
    indices = [i for i,g in enumerate(genes) if g in keep]
    target = [-1. if genes[i] in signed['UP'] else 1. for i in indices]
    check(set(target)=={-1.,1.}, 'no bidirectional coverage')
    return indices,target


def sensitivity(path, config):
    check(file_hash(path)==config['activities_sha256'], 'assay checksum mismatch')
    hits = load(path)['activities']
    target = config['target_assay']
    other = set(config['controls'].values())
    assay = defaultdict(lambda:defaultdict(list))
    excluded = 0
    for x in hits:
        check(x['document_chembl_id']=='CHEMBL1201861' and x['assay_chembl_id'] in other | {target} and
              (x['standard_type'],x['standard_units'],x['standard_relation'])==('IC50','nM','=') and
              float(x['standard_value'])>0 and not x['potential_duplicate'] and x['data_validity_comment'] is None,
              'unexpected assay record')
        structure = describe_smiles(x['canonical_smiles'])
        if not structure:
            excluded += 1
            continue
        assay[structure['parent_id']][x['assay_chembl_id']].append(math.log10(float(x['standard_value'])))
    library = []
    for key, records in sorted(assay.items()):
        if target not in records or len(records)-1 < config['min_comparators']:
            continue
        reference = median(median(records[aid]) for aid in other if aid in records)
        library.append(dict(parent_id=key,context_id='HuH-7', selectivity=reference-median(records[target]),
                            viability_stratum='strong' if reference<=config['viability_stratum_log10nm'] else 'other'))
    return library, dict(total_rows=len(hits),invalid_structure=excluded, unique_parents=len(assay),
                         huh7_parents=sum(target in v for v in assay.values()), eligible=len(library))


def prepare(config, root, source, out):
    receipt = load(root/'receipt.json')
    check(config['external_only'] and config['checkpoint_fold']==0, 'only predeclared case supported')
    for name in ('public.npz','controls.npy'):
        check(file_hash(root/name)==receipt['data_sha256'][name], 'changed features')
    indices, target = reversal(source/'acevedo_msigdb',config,receipt['genes'])
    library, audit = sensitivity(source/'chembl37_hcc/activities.json',config)
    with np.load(root/'public.npz', allow_pickle=False) as panel:
        tr,va,_ = members(panel['group'],0)
        active = tr[np.char.startswith(panel['ids'][tr],'HUH7:')]
        check(len(active)>0, 'no HuH-7 control in training partition')
        controls = np.unique(np.load(root/'controls.npy',mmap_mode='r',allow_pickle=False)[active],axis=0)
        from rdkit import rdBase
        with rdBase.BlockLogs():
            def registered(rows):
                return {(d['parent_id'],d['scaffold_id']) for smi in np.unique(panel['smiles'][rows])
                        if (d:=describe_smiles(smi)) is not None}
            seen, valid = registered(tr),registered(va)
    parents = [x['parent_id'] for x in library]
    baseline = controls.mean(0).tolist()
    train = [dict(parent_id=x,scaffold_id=y) for x,y in sorted(seen)]
    public = dict(baseline=baseline, indices=indices,target=target,library=parents,config=config,
                  dataset_sha256=digest(receipt), chemistry=rdkit_version())
    audit.update(up=target.count(-1.),down=target.count(1.),huh7_rows=len(active), controls=len(controls),
                 train_overlap=len(set(parents) & {p for p,_ in seen}),
                 validation_overlap=len(set(parents) & {p for p,_ in valid}))
    check(len(parents)>=config['top_k'], 'insufficient library')
    out.mkdir(exist_ok=False,parents=True)
    private = dict(library=library, training=train,validation_parents=sorted(p for p,_ in valid))
    save(out/'public.json',public)
    save(out/'private.json',private)
    save(out/'manifest.json',dict(public=digest(public),private=digest(private),audit=audit,
                                   code=source_hash('benchmarks/hcc.py')))
    print(audit)


def submit(public_path, runs, out, device):
    import random
    import torch
    from rdkit import rdBase
    from ..training.drug_blind import WideContext, runtime
    from ..models.search import search
    public = load(public_path)
    cfg = public['config']
    plan = load(runs/'plan.json')
    check(plan['dataset_sha256']==public['dataset_sha256'] and cfg['checkpoint_fold']==0, 'wrong dataset')
    check(rdkit_version()==public['chemistry'], 'wrong chemistry')
    ck = runs/'fold0/full'
    meta = load(ck/'fit.json')
    check(file_hash(ck/'best.pt')==meta['model_sha256'] and not meta['no_action'], 'wrong checkpoint')
    runtime(device, plan['config']['training_seed'])
    net = WideContext(plan['config'])
    net.load_state_dict(torch.load(ck/'best.pt',map_location='cpu',weights_only=True))
    net.eval().to(device)
    protocol = dict(task='disease_generation', unique_top_k=cfg['top_k'], attempts_per_query=cfg['attempts'],
                    scoring_calls_per_query=cfg['score_calls'])
    q = public['indices']
    seeds = cfg['seeds']
    with torch.no_grad(), rdBase.BlockLogs():
        baseline = torch.tensor([public['baseline']],device=device)
        context = net.context(baseline,baseline.new_tensor([[10000,24]]))[1]
        target = baseline.new_tensor(public['target'])
        signal = net.response(context,net.encode_parents(public['library']))[:,q]
        scores = dict(zip(public['library'],-np.sqrt((signal-target).square().mean(1).cpu().numpy()).astype(float)))
        attempts, random_scores = {}, []
        for seed in seeds:
            rng = random.Random(seed)
            random_scores.append({parent:rng.random() for parent in public['library']})
            ledgers = [search(net,context,target,protocol,cfg['search'],seed,independent=arm,mask=q)
                       for arm in (False,True)]
            check(ledgers[0][1]==ledgers[1][1], 'mismatched starts')
            attempts[str(seed)] = [x[0] for x in ledgers]
    result = dict(public=digest(public), model_sha256=meta['model_sha256'], scores=scores,
                  random=random_scores, attempts=attempts,protocol=protocol,
                  code=source_hash('benchmarks/hcc.py','models/search.py','training/drug_blind.py'))
    save(out,result)
    print('locked aggregate case',digest(result))


def score(views, submission, out):
    from rdkit import rdBase
    public,private,manifest = (load(views/(k+'.json')) for k in ('public','private','manifest'))
    predictions = load(submission)
    check(digest(public)==manifest['public']==predictions['public'] and digest(private)==manifest['private'],
          'case mismatch')
    cfg = public['config']
    p = dict(task='disease_screening',unique_top_k=cfg['top_k'],score_direction='higher',
             sensitivity_threshold=cfg['threshold_log10'],minimum_coverage=cfg['min_coverage'])
    seen = set(private['validation_parents']) | {r['parent_id'] for r in private['training']}
    screened = {}
    for name, lib in [('complete',private['library']), ('unseen', [r for r in private['library'] if r['parent_id'] not in seen])]:
        if not lib:
            screened[name] = {'n':0}
            continue
        q = dict(query_id='aggregate',context_id='HuH-7',evidence_type='independent_sensitivity',
                 endpoint_source=cfg['source'], library=lib)
        evaluator = DiseaseScreening(p,{'panel':public['indices']},{'aggregate':q})
        def screen(scores):
            row = dict(query_id='aggregate',status='ok',seed=0,scores={r['parent_id']:scores[r['parent_id']] for r in lib})
            return evaluator.score(q,row).values
        screen_base = [screen(s) for s in predictions['random']]
        val = screen(predictions['scores'])
        keys = ['enrichment_at_k','hit_rate_at_k','sensitivity_auroc','selectivity_spearman']
        screened[name]=dict(n=len(lib), positives=sum(x['selectivity']>=p['sensitivity_threshold'] for x in lib),
                            model=val, random={key:mean(s[key] for s in screen_base) if all(s[key] is not None for s in screen_base)
                                               else None for key in keys})
    # No proxy, no invented target vector or donor. Reuse just the structural ledger.
    pg = dict(predictions['protocol'],chemistry='rdkit',chemistry_version=public['chemistry'])
    q = {'query_id':'aggregate'}
    identity = dict(training=private['training'], queries=[q], panel=public['indices'], split_id=digest(public))
    tokens = bindings(pg,identity)
    assessment = dict(task='disease_generation', chemistry_version=public['chemistry'], results=[], **tokens)
    collector = StructuralLedger(pg,identity,{'aggregate':q},assessment,tokens)
    structural = {}
    for i, name in enumerate(('full','prior')):
        records = []
        with rdBase.BlockLogs():
            for seed in cfg['seeds']:
                metrics = Score()
                collector.collect(q,predictions['attempts'][str(seed)][i],metrics)
                records.append(dict(seed=seed,metrics=metrics.values,audit=metrics.audit))
        means = {k:mean(r['metrics'][k] for r in records) if all(r['metrics'][k] is not None for r in records) else None
                 for k in records[0]['metrics']}
        structural[name] = dict(runs=records, means=means, heldout_module_cosine=None)
    report = dict(evidence='single aggregate case; not patient benchmark or experimental rescue',
                  manifest_sha256=digest(manifest), predictions_sha256=digest(predictions),
                  audit=manifest['audit'], screening=screened, generation=structural)
    save(out,report)
    print('case',screened['complete']['n'],screened['complete']['model']['enrichment_at_k'],structural['full']['means']['validity'])
