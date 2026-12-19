"""Sealed, validation-only sci-Plex function ablation. No test data or online assets."""
from __future__ import annotations

import copy
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ..data.artifacts import file_hash, save, source_hash
from ..evaluation.cli import load
from ..evaluation.validation import check, digest
from ..models.conditional import ConditionalJEPA
from ..models.molecule import MoleculeVAE
from ..models.response_function import PanelModel, ResponseHead, interaction_basis, residual
from .fit import audit_folds, restore, runtime, tensors, training_code

ROOT = Path(__file__).resolve().parents[3]
FIT = ROOT / 'data/processed/sciplex_v1/fit'
OLD = ROOT / 'runs/sciplex_v2'
CONFIG = ROOT / 'configs/experiments/response_sciplex.json'


def code_id():
    return digest([training_code(),source_hash('training/response_function.py','models/response_function.py',
                                               'evaluation/validation.py','data/artifacts.py','evaluation/cli.py')])


def inputs():
    cfg = load(CONFIG)
    cases = [load(FIT / (key+'.json')) for key in ('train','validation','panel')]
    train, val, panel = cases
    for key, rows in zip(('train','validation','panel'), cases):
        check(digest(rows) == cfg['fold_sha256'][key], 'unexpected '+key+' data/order/panel')
    audit_folds(dict(train=train,validation=val))
    old_cfg = load(ROOT/'configs/experiments/sciplex_scaffold.json')
    for name, sha in cfg['v1_run_sha256'].items():
        d = OLD/name
        check(file_hash(d/'run.json') == sha, 'wrong v1 provenance')
        meta = load(d/'run.json')
        check(meta['config']==old_cfg and meta['code_sha256']==training_code() and
              meta['model_sha256']==file_hash(d/'best.pt') and
              [meta[k] for k in ['training_corpus_sha256','validation_sha256','panel_sha256']]
              == [cfg['fold_sha256'][k] for k in ('train','validation','panel')], 'v1 binding mismatch')
    return cfg, old_cfg, train, val, panel


class Design:
    """Observed rows only. Pair indices are not cross-products of unrelated replicates."""
    def __init__(self, rows, device):
        self.names = sorted({r['parent_id'] for r in rows})
        self.keys = sorted({r['context_id'] for r in rows})
        parent = {m:i for i,m in enumerate(self.names)}
        context = {k:i for i,k in enumerate(self.keys)}
        reps, groups, baselines, strata = defaultdict(dict), {}, {}, {}
        scaffolds = {}
        ix, ic = [], []
        for row, item in enumerate(rows):
            i,c,r = parent[item['parent_id']],context[item['context_id']],item['replicate']
            check(r in ('rep1','rep2') and r not in reps[i,c], 'duplicate or unsupported replicate')
            check(scaffolds.setdefault(i,item['scaffold_id']) == item['scaffold_id'], 'parent drift')
            check(groups.setdefault((i,c),item['replicate_group']) == item['replicate_group'], 'pair drift')
            check(baselines.setdefault((c,r),item['baseline']) == item['baseline'], 'nonshared baseline')
            key = (item['dose_nm'],item['time_h'],item['cell_id'],item['batch'])
            check(strata.setdefault(c,key)==key, 'context drift')
            reps[i,c][r] = row
            ix.append(i); ic.append(c)
        check(len(set(groups.values()))==len(groups) and len(set(strata.values()))==len(strata), 'aliased groups')
        self.scaffolds = [scaffolds[i] for i in range(len(parent))]
        self.strata = [strata[i] for i in range(len(context))]
        self.pairs = sorted(k for k,v in reps.items() if len(v)==2)
        self.reps = torch.tensor([[reps[k][r] for r in ('rep1','rep2')] for k in self.pairs],device=device)
        check(len(self.pairs)>0, 'no double observations')
        self.i, self.c = [torch.tensor(x,device=device) for x in (ix,ic)]
        self.q = interaction_basis(self.i[self.reps[:,0]], self.c[self.reps[:,0]])
        self.weights = torch.tensor([1/(len(reps[i,c])*len(reps)) for i,c in zip(ix,ic)],device=device)
        self.x = torch.tensor([r['baseline'] for r in rows], device=device, dtype=torch.float32)
        self.dt = torch.tensor([[r['dose_nm'],r['time_h']] for r in rows],device=device,dtype=torch.float32)
        self.delta = torch.tensor([r['observed'] for r in rows],device=device,dtype=torch.float32)-self.x
        check(torch.isfinite(self.delta).all() and torch.isfinite(self.dt).all(), 'nonfinite observation')
        self.replicates, self.n_groups = reps, len(reps)

    def paired(self, matrix):
        return matrix[self.reps].mean(1)

    def background(self):
        """Fit on training parents only; equal weight per parent within context."""
        fold = {s:i%5 for i,s in enumerate(sorted(set(self.scaffolds),key=lambda s:digest(['response',s])))}
        base = torch.empty_like(self.delta)
        panel, controls = [], []
        for c in range(len(self.keys)):
            by_parent = [(i,list(v.values())) for (i,k),v in self.replicates.items() if k == c]
            means = torch.stack([self.delta[ids].mean(0) for _,ids in by_parent])
            panel.append(means.mean(0))
            controls.append(torch.stack([self.x[next(v[r] for (i,k),v in self.replicates.items() if k==c and r in v)]
                                         for r in ('rep1','rep2')]).mean(0))
            for f in range(5):
                valid = [j for j,(i,_) in enumerate(by_parent) if fold[self.scaffolds[i]] == f]
                other = [j for j,(i,_) in enumerate(by_parent) if fold[self.scaffolds[i]] != f]
                check(other, 'empty inner training fold')
                if valid:
                    base[[row for j in valid for row in by_parent[j][1]]] = means[other].mean(0)
        dt = self.dt.new_tensor([s[:2] for s in self.strata])
        return base,(torch.stack(controls),dt,torch.stack(panel),self.delta.square().mean().sqrt().clamp_min(1e-5))


def head_config(cfg, old_cfg, arm):
    return dict(dim=old_cfg['fit']['latent_dim'], genes=977, contexts=8, width=cfg['head_width'],
                rank=cfg['rank'], arm=arm)


def warmup(train, cfg, device):
    """Replay the v1 initialization stream without using a selected joint encoder."""
    runtime(device, cfg['seed'])
    vae = ConditionalJEPA(genes=train.delta.size(1), **{k:cfg[k] for k in ('hidden_dim','latent_dim','max_length')}).to(device).molecule
    tokens = vae.tokenize(train.names)
    opt = torch.optim.AdamW(vae.parameters(), lr=cfg['lr'])
    log = []
    for step in range(1,cfg['vae_warmup_steps']+1):
        t = tokens[torch.randperm(len(tokens),device=device)[:cfg['batch_size']]]
        rec,kl = vae.loss(t,*vae.encode(t))
        opt.zero_grad(set_to_none=True)
        (rec+cfg['beta']*kl).backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%100==0:
            log.append([step,rec.item(),kl.item()])
    return vae.eval().requires_grad_(False), log


def function_objective(model, tr, z, oof, cfg):
    panel = model.head.training_panel(z)
    pred = panel[tr.i,tr.c]
    # Cross-fitted background only for point labels. Projection uses a single shared
    # baseline per condition; fold-specific offsets would induce artificial interactions.
    point = (((tr.delta-oof)/model.scale-pred).square().mean(1)*tr.weights).sum()
    cross = residual(tr.q.to(pred),tr.paired(pred-tr.delta/model.scale)).square().mean()
    shrink = (panel-panel.mean(1,keepdim=True)).square().mean()
    weight = cfg['interaction_weight'] if model.head.arm in ('M4','M5') else 0.
    return point+weight*cross+cfg['shrink']*shrink


def publish_prediction(out, name, pred, **extra):
    check(torch.isfinite(pred).all(), 'nonfinite prediction')
    path = out/(name+'.npz')
    with path.open('xb') as stream:
        np.savez(stream,delta=pred.detach().cpu().numpy(),**extra)
    return file_hash(path)


def save_state(path, module):
    with path.open('xb') as stream:
        torch.save({k:v.detach().cpu() for k,v in module.state_dict().items()},stream)
    return file_hash(path)


def fit_arm(tr, val, warm, bg, cfg, old_cfg, seed, arm, out):
    device = tr.delta.device
    torch.manual_seed(seed)
    joint = arm == 'M5'
    vae = copy.deepcopy(warm).requires_grad_(joint)
    head = ResponseHead(**head_config(cfg,old_cfg,arm)).to(device)
    oof, ref = bg
    model = PanelModel(vae,head,*ref)
    train_tok, val_tok = [vae.tokenize(data.names) for data in (tr,val)]
    ctx = model.context(val.x,val.dt)
    check((ctx.argmax(1)==val.c).all() and (model.context(tr.x,tr.dt).argmax(1)==tr.c).all(),
          'public context does not match this development design')
    params = [dict(params=head.parameters(),lr=cfg['lr'])]
    if joint:
        params.append(dict(params=vae.parameters(),lr=cfg['vae_lr']))
    opt = torch.optim.AdamW(params)
    with torch.no_grad():
        z = vae.encode(train_tok)[0]; v = vae.encode(val_tok)[0]
    best, history = float('inf'), []
    for step in range(cfg['steps']+1):
        if step:
            head.train(); vae.train(joint)
            if joint:
                z,lv = vae.encode(train_tok)
            loss = function_objective(model,tr,z,oof,cfg)
            if joint:
                rec,kl = vae.loss(train_tok,z,lv)
                loss = loss + cfg['rec_weight']*(rec+old_cfg['fit']['beta']*kl)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            model.eval()
            if joint:
                z = vae.encode(train_tok)[0]; v = vae.encode(val_tok)[0]
            head.bind(z)
            pred = model.response(ctx,v[val.i])
            score = (pred-val.delta).square().mean().item()
            check(np.isfinite(score),'nonfinite validation loss')
            history.append(score)
            if score < best:
                best, best_step = score, step
                state = copy.deepcopy(model.state_dict())
    terminal = pred.cpu().numpy()
    model.load_state_dict(state)
    with torch.no_grad():
        v = model.encode_parents(val.names)
        pred = model.response(ctx,v[val.i])
        coords = head.coordinates(v,model.scale)
        direct = (head(v)*model.scale).double().flatten(1) / (head.genes*head.contexts)**.5
        error = (torch.cdist(coords,coords)-torch.cdist(direct,direct)).abs().max().item()
        check(error < 1.e-6, 'function metric mismatch')
    name = f'{arm}_{seed}'
    return dict(arm=arm,seed=seed,step=best_step,history=history,parameters=sum(p.numel() for p in head.parameters()),
                coordinate_error=error, model=save_state(out/(name+'.pt'),model),
                prediction=publish_prediction(out,name,pred,terminal=terminal,coordinates=coords.cpu().numpy()))


def run(out, device):
    start = monotonic()
    cfg, old_cfg, train, val, _ = inputs()
    env = runtime(device,old_cfg['fit']['seed'])
    check(env['rdkit']==old_cfg['rdkit'], 'unexpected RDKit')
    tr, va = (Design(rows,device) for rows in (train,val))
    check(tr.strata==va.strata and (len(tr.pairs),len(va.pairs))==(771,179), 'unexpected design')
    out.mkdir(exist_ok=False,parents=True)
    plan = dict(config=cfg,env=env,code=code_id(),old_config=old_cfg,
                contexts=tr.keys,counts=[[len(d.names),len(set(d.scaffolds)),d.n_groups,len(d.pairs)] for d in (tr,va)])
    save(out/'plan.json',plan)
    results = {}
    for arm,folder in [('M0','full'),('M1_old','no_action')]:
        m,meta = restore(OLD/folder,device)
        tok,x,y,dt,_ = tensors(val,m,sorted(set(r['cell_id'] for r in train)),device)
        with torch.no_grad():
            p = torch.cat([m.response(m.context(a,b)[1],m.molecule.encode(t)[0])
                           for a,b,t in zip(x.split(96),dt.split(96),tok.split(96))])
        score = (p-(y-x)).square().mean(1).mean().item()
        check(abs(score-meta['val_delta_mse'])<1e-8, 'v1 replay changed')
        results[arm] = dict(arm=arm, prediction=publish_prediction(out,arm,p), val_mse=score)
    bg = tr.background()
    warm, curve = warmup(tr,old_cfg['fit'],device)
    old_warm = save_state(out/'warmup.pt',warm)
    ref = PanelModel(warm,ResponseHead(**head_config(cfg,old_cfg,'M2')).to(device),*bg[1])
    p = ref.context(va.x,va.dt) @ ref.background
    results['M1'] = dict(arm='M1', prediction=publish_prediction(out,'M1',p))
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            info = fit_arm(tr,va,warm,bg,cfg,old_cfg,seed,arm,out)
            results[f'{arm}_{seed}'] = info
            print(arm,seed,'step',info['step'],'mse',min(info['history']),flush=True)
    check(code_id()==plan['code'] and load(CONFIG)==cfg, 'changed while training')
    save(out/'locked.json',dict(plan=file_hash(out/'plan.json'),results=results,warmup=old_warm,
                               warmup_log=curve,elapsed=monotonic()-start))
    print('locked',file_hash(out/'locked.json'),flush=True)


def locked(out, expected):
    check(file_hash(out/'locked.json')==expected,'unexpected run lock')
    lock = load(out/'locked.json'); plan = load(out/'plan.json')
    check(lock['plan']==file_hash(out/'plan.json') and plan['code']==code_id() and plan['config']==load(CONFIG),
          'stale plan or code')
    return plan,lock


def reload_arm(out, plan, lock, arm, seed, device):
    name = f'{arm}_{seed}'
    entry = lock['results'][name]; path = out/(name+'.pt')
    check(entry['arm']==arm and entry['seed']==seed and file_hash(path)==entry['model'],'incorrect checkpoint')
    old = plan['old_config']
    vae = MoleculeVAE(**{k:old['fit'][k] for k in ['latent_dim','hidden_dim','max_length']})
    state = torch.load(path,map_location='cpu',weights_only=True)
    head = ResponseHead(**head_config(plan['config'],old,arm))
    model = PanelModel(vae,head,*(state[k] for k in ('controls','dt','background','scale')))
    model.load_state_dict(state,strict=True)
    return model.to(device).eval().requires_grad_(False)
