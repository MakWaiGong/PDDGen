"""Score sealed stages offline. Cross-check every structural union two ways.

No reference or cluster labels are used by the search process. Intermediate
receipts do not count as completed arms until both run locks have been checked.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
from statistics import mean
from time import monotonic

import numpy as np
import torch
from rdkit import rdBase, DataStructs

from search_r3 import CONFIG, ROOT, R2, validate, provenance, file_hash, load, save, check, digest
from coverage_index import sources, matrix, similarities, bv, describe_smiles
from coverage_verify import dense, intersections
from coverage_clusters import cluster
from coverage_curves import next_leaders


def code():
    return {k:file_hash(Path(__file__).with_name(k+'.py')) for k in
            ('audit_search_r3', 'coverage_verify', 'coverage_index', 'coverage_clusters',
             'coverage_curves', 'search_r3')}


def validate_plan(root, seed, cfg):
    validate(cfg)
    old = provenance(cfg)
    path = root / str(seed) / 'plan.json'
    plan = load(path)
    check(plan['seed'] == seed and seed in cfg['seeds'] and plan['cfg'] == cfg and
          plan['settings'] == file_hash(CONFIG) and plan['source'] == code()['search_r3'] and
          plan['r2_source'] == old['source'] and plan['prompt_ids'] == old['prompt_ids'] and
          all(plan['env'][k] == old['env'][k] for k in ('torch','rdkit')), 'changed plan')
    return file_hash(path)


class References:
    def __init__(self, cfg, device):
        _, self.cols, bits = sources(R2, cfg['r2_reference'])
        check({k:b-a for k,(a,b) in self.cols.items()} == {'dpb':8146,'m7':1039,'val':23}, 'bad reference')
        self.device = device
        data = matrix(bits)
        self.lengths = np.diff(data.indptr).astype('f4')
        self.sparse = data.T.tocsr()
        self.dense = dense(bits,device).T.contiguous()
        self.sizes = self.dense.sum(0,dtype=torch.int32)
        self.native = [bv(row) for row in bits]
        self.pairs = self.sampled = 0

    def measure(self, fingerprints):
        a,b = self.cols['dpb']
        masks = {k:np.zeros(right-left, dtype=bool) for k,(left,right) in self.cols.items()}
        masks.update({k:np.zeros(b-a,dtype=bool) for k in ('lo','hi')})
        # Per-reference *first* score indices allow exact paired score-prefix truncation.
        first = np.zeros(b-a,dtype='i4')
        for offset in range(0,len(fingerprints),256):
            block = fingerprints[offset:offset+256]
            fast = intersections(block,self.dense,self.sizes,self.device)
            slow = similarities(block,self.sparse,self.lengths)
            native = np.asarray(DataStructs.BulkTanimotoSimilarity(bv(block[0]),self.native))
            check(np.max(np.abs(native-slow[0])) < 1e-7, 'native fingerprint mismatch')
            self.sampled += len(native)
            self.pairs += slow.size
            for k in (3,4,5):
                check(np.array_equal(fast>=k, slow>=np.float32(k/10)) and
                      np.array_equal(native>=k/10,fast[0]>=k), 'threshold mismatch')
            for name,(left,right) in self.cols.items():
                masks[name] |= fast[:,left:right].max(0) >= 4
            f = fast[:,a:b]
            masks['lo'] |= f.max(0) >= 3
            masks['hi'] |= f.max(0) >= 5
            success = f >= 4
            new = (first == 0) & success.any(0)
            first[new] = offset + success[:,new].argmax(0) + 1
        check(np.array_equal(first>0,masks['dpb']), 'first visit mismatch')
        return ({k:np.flatnonzero(v).tolist() for k,v in masks.items()}, first[first>0].tolist())


def stage(base, seed, tag, ref, cfg):
    root = base/str(seed)
    plan = validate_plan(base,seed,cfg)
    raw = root/(tag+'.jsonl.gz')
    entry = load(root/(tag+'.json'))
    b = cfg['large']
    init = tag == 'initial'
    width = b['initial'] if init else b['width']
    steps = 1 if init else b['rounds']
    start = 0 if init else b['initial']
    groups = 0 if init else cfg['arms'][tag][0]
    check(entry['plan'] == plan and entry['hash'] == file_hash(raw) and entry['bytes'] == raw.stat().st_size and
          (entry['first'],entry['width'],entry['rounds'],entry['draws']) == (start,width,steps,8*width*steps),
          'stage hash or dimensions')
    dest = root/(tag+'.audit.gz')
    before, sampled = ref.pairs, ref.sampled
    begin = monotonic()
    counts = Counter()
    describe = lru_cache(16384)(describe_smiles)
    with gzip.open(raw,'rt',encoding='utf8') as fh, gzip.open(dest,'xt',encoding='utf8',compresslevel=1) as out, rdBase.BlockLogs():
        for r, (q,s,offset,leaders,attempts) in enumerate(map(json.loads,fh)):
            check(q == r%8 and s == seed and offset == start+width*(r//8) and
                  len(leaders) == groups and len(attempts) == width and r < steps*8, 'trajectory order')
            events, bits, other = [], [], []
            batch = Counter()
            for pos, item in enumerate(attempts):
                status,text = item[:2]
                check(status in ('ok','empty','syntax','chemistry','duplicate','length') and
                      len(item) == (6 if status=='ok' else 2), 'unknown status')
                batch[status] += 1
                if status in ('ok','duplicate','length'):
                    desc = describe(text)
                    check(desc is not None, 'false valid')
                    if status != 'ok':
                        other.append([offset+pos, status, desc['parent_id']])
                        continue
                    parent,sc,loss,depth = item[2:]
                    check(desc['parent_id'] == parent and desc['scaffold_id'] == sc and
                          math.isfinite(loss) and loss>=0 and type(depth) is int, 'event drift')
                    events.append([offset+pos,parent,sc,loss,depth])
                    bits.append(desc['fingerprint'])
                elif status == 'empty':
                    check(text is None, 'nonempty decode')
                else:
                    check(isinstance(text,str), 'missing raw string')
            masks, first = ref.measure(bits)
            counts.update(batch)
            print(json.dumps([q,s,offset,leaders,batch,events,other,masks,first],separators=(',',':'),allow_nan=False),file=out)
    check(counts['ok'] == entry['calls'] and sum(counts.values()) == entry['draws'] and
          file_hash(raw) == entry['hash'] and ref.pairs-before == counts['ok']*9208, 'stage totals')
    receipt = dict(seed=seed,tag=tag,stage=entry,source=code(),reference=cfg['r2_reference'],index=file_hash(dest),
                   counts=counts,pairs=ref.pairs-before,native_pairs=ref.sampled-sampled,seconds=monotonic()-begin)
    save(root/(tag+'.audit.json'),receipt)
    print('verified',seed,tag,receipt['pairs'],round(receipt['seconds'],1),file_hash(root/(tag+'.audit.json')),flush=True)


class Replay:
    """Only integer positions, exact IDs, score ordinals and scaffold labels. No model objects."""
    def __init__(self):
        self.bank, self.seen, self.scaffolds = {}, set(), set()
        self.totals, self.first = Counter(), {}
        self.union = defaultdict(set)
        self.offset = self.complete = self.productive = 0
        self.leaders, self.waiting, self.effective = [], [], []
        self.groups, self.migrate, self.stride = 0, False, 1

    def promote(self, new):
        if self.migrate:
            self.leaders = next_leaders(self.leaders, self.bank, new)
        elif self.groups:
            for idx in new:
                slot = idx % self.groups
                old = self.leaders[slot]
                if old is None or self.bank[idx][0] < self.bank[old][0]:
                    self.leaders[slot] = idx

    def branch(self, groups, migrate, stride):
        x = deepcopy(self)
        x.groups, x.migrate, x.stride = groups, migrate, stride
        x.leaders = [None]*groups
        x.promote(list(x.bank))
        x.occupied = sum(a is not None for a in x.leaders)
        return x

    def record(self, row, max_len):
        q, seed, start, leaders, batch, events, other, masks, first = row
        check(self.offset == start and self.leaders == leaders, 'parent or migration drift')
        self.totals.update(batch)
        self.offset += sum(batch.values())
        new = []
        previous = len(self.bank)
        all_events = [(i,'ok',name) for i,name,_,_,_ in events]+[tuple(x) for x in other]
        last = start-1
        for idx,status,name in sorted(all_events):
            check(last < idx < self.offset and ((name in self.seen) == (status=='duplicate')), 'wrong duplicate or order')
            check(status=='duplicate' or (len(name)>max_len) == (status=='length'), 'incorrect length gate')
            self.seen.add(name)
            last = idx
        for idx, _, sc, loss, depth in events:
            slot = idx%self.groups if self.groups else None
            parent = leaders[slot] if self.groups else None
            check(depth == (0 if parent is None else self.bank[parent][2]+1), 'depth drift')
            self.bank[idx] = (loss,sc,depth)
            if sc:
                self.scaffolds.add(sc)
            new.append(idx)
        check(new == sorted(new) and len(new) == batch.get('ok',0), 'score order')
        for k, ids in masks.items():
            self.union[k].update(ids)
        for ref, number in zip(masks['dpb'], first, strict=True):
            check(1<=number<=len(new), 'first event out of range')
            self.first.setdefault(ref,previous+number)
        check(self.first.keys() == self.union['dpb'], 'coverage drift')
        if start:
            self.waiting.extend(new)
            if (self.complete+1)*self.stride*sum(batch.values()) == self.offset-self.init:
                z = Counter(idx%self.groups for idx in self.waiting) if self.groups else Counter()
                self.productive += sum(leaders[j] is not None for j in z)
                self.effective.append(sum(z.values())**2 / sum(t*t for t in z.values()) if z else 0.)
                self.promote(self.waiting)
                self.complete += 1
                self.waiting.clear()
        else:
            self.init = self.offset
            self.initial_scored = len(self.bank)

    def snapshot(self):
        scored = len(self.bank)
        valid = len(self.seen)+self.totals['duplicate']
        check(scored+self.totals['length'] == len(self.seen) and self.totals['ok'] == scored,
              'incorrect unique denominator')
        return dict(attempts=self.offset,valid=valid,scored=scored,unique=len(self.seen),scaffolds=len(self.scaffolds),
                    validity=valid/self.offset,valid_unique_yield=len(self.seen)/self.offset,
                    dpb=len(self.first)/8146,covered=len(self.first),lo=len(self.union['lo'])/8146,
                    hi=len(self.union['hi'])/8146,m7=len(self.union['m7'])/1039,val=len(self.union['val'])/23,
                    max_depth=max((z[2] for z in self.bank.values()),default=0),
                    effective=mean(self.effective) if self.effective and self.groups else None,
                    occupied=self.occupied if self.groups else None,
                    productive=self.productive/self.groups if self.groups else None,
                    rounds=self.complete if self.groups else 0, initial_scored=self.initial_scored)


def matched(first, calls):
    return sum(n<=calls for n in first.values())/8146


def summarize(base, locks):
    cfg = load(CONFIG)
    b = validate(cfg)
    check(len(locks) == len(cfg['seeds']) == 2, 'two locks required')
    check(file_hash(R2/'clusters.json') == cfg['r2_groups'], 'cluster mismatch')
    groups = load(R2/'clusters.json')['groups']
    max_len = load(ROOT/'configs/experiments/sciplex_scaffold.json')['fit']['max_length']
    check(max_len==192 and len(groups)==8 and len(set(groups))==7, 'wrong cohort')
    arms = cfg['arms']
    rows, snapshots, receipts, timings = [], [], {}, {}
    totals = Counter()
    for seed, expected in zip(cfg['seeds'],locks,strict=True):
        root = base/str(seed)
        plan = validate_plan(base,seed,cfg)
        check(file_hash(root/'locked.json') == expected, 'unbound run')
        lock = load(root/'locked.json')
        check(lock['plan']==plan and set(lock['logs']) == set(arms)|{'initial'}, 'incomplete search lock')
        timings[seed] = lock['elapsed_seconds']
        initial = [Replay() for _ in range(8)]
        pairs = defaultdict(dict)
        for name in ['initial',*arms]:
            path = root/(name+'.audit.json')
            rec = load(path)
            entry = lock['logs'][name]
            check(rec['source']==code() and rec['seed']==seed and rec['tag']==name and rec['reference']==cfg['r2_reference'] and
                  rec['stage']==entry==load(root/(name+'.json')) and entry['plan']==plan and
                  file_hash(root/(name+'.jsonl.gz'))==entry['hash'] and file_hash(root/(name+'.audit.gz'))==rec['index'],
                  'inconsistent score receipt')
            receipts[f'{seed}/{name}'] = file_hash(path)
            totals.update(draws=entry['draws'],calls=entry['calls'],pairs=rec['pairs'],native_pairs=rec['native_pairs'])
            paths = initial if name=='initial' else [x.branch(*arms[name]) for x in initial]
            if name!='initial':
                for q,x in enumerate(paths):
                    snapshots.append(dict(seed=seed,query=q,arm=name,**x.snapshot()))
            observed = Counter()
            with gzip.open(root/(name+'.audit.gz'),'rt',encoding='utf8') as fh:
                for n, row in enumerate(map(json.loads,fh)):
                    q = n%8
                    check(row[:2]==[q,seed] and sum(row[4].values())==entry['width'],'wrong query sequence')
                    paths[q].record(row,max_len)
                    observed.update(row[4])
                    if name!='initial' and paths[q].offset in b['checkpoints']:
                        snapshots.append(dict(seed=seed,query=q,arm=name,**paths[q].snapshot()))
            check(observed==rec['counts'] and sum(observed.values())==entry['draws'],'incomplete observations')
            if name!='initial':
                for q,x in enumerate(paths):
                    check(x.offset==b['attempts'] and not x.waiting and x.complete*arms[name][2]==24,'missing round')
                    pairs[q][name] = (x.snapshot(), x.first)
            del paths
        for q, trial in pairs.items():
            score_cap = min(z['scored'] for z,_ in trial.values())
            pair_cap = min(trial[k][0]['scored'] for k in ('islands256','local256'))
            for name, (stats,first) in trial.items():
                rows.append(dict(seed=seed, query=q, arm=name, **stats, matched_n=score_cap,
                            matched=matched(first,score_cap), paired_n=pair_cap if name in ('islands256','local256') else None,
                            paired=matched(first,pair_cap) if name in ('islands256','local256') else None))
    check(totals['draws']==cfg['limits']['physical_draws'] and len(rows)==96 and len(snapshots)==480,
          'incomplete run')
    def avg(items):
        return {k:mean(x[k] for x in items) if all(x[k] is not None for x in items) else None
                for k in items[0] if k not in ('query','arm','seed')}
    summary = {a:avg([x for x in rows if x['arm']==a]) for a in arms}
    by_budget = {a:{n:avg([x for x in snapshots if x['arm']==a and x['attempts']==n])
                    for n in b['checkpoints']} for a in arms}
    contrasts = {}
    def means(a,k):
        return np.array([mean(x[k] for x in rows if x['query']==q and x['arm']==a) for q in range(8)])
    for other in cfg['controls']:
        for field in ['dpb','matched']+(['paired'] if other=='local256' else []):
            diff = means('islands256',field)-means(other,field)
            contrasts[field+'-'+other] = dict(prompt_mean=float(diff.mean()),by_query=diff.tolist(),**cluster(diff,groups))
    result = dict(locks=locks,source=code(),config=file_hash(CONFIG),totals=totals,timings=timings,receipts=receipts,
                  rows=rows,summary=summary,checkpoints=by_budget,contrasts=contrasts,details=snapshots)
    save(base/'summary.json',result)
    for a,x in summary.items():
        print(a,'DPB',x['dpb'],'matched',x['matched'],'scores',x['scored'])
    print('summary',file_hash(base/'summary.json'),totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('stage','summary'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--locks',nargs=2)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--tags',nargs='+')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args = parser.parse_args()
    config = load(CONFIG)
    if args.action == 'stage':
        validate_plan(args.out,args.seed,config)
        check(args.tags and len(set(args.tags)) == len(args.tags) and
              set(args.tags) <= set(config['arms'])|{'initial'}, 'unexpected stage')
        references = References(config,args.device)
        for tag in args.tags:
            stage(args.out,args.seed,tag,references,config)
    else:
        check(args.locks,'missing commitments')
        summarize(args.out,args.locks)
