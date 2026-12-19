"""Drug-blind v2 metric definitions, evaluated with bounded memory.

Reference: baijinming97/drug-perturbation-benchmark at 55edbfefbbd94a8e09387c3b1dc28a6b4f343f0e,
experiments/_shared/evaluation/evaluate_all.py. No upstream Python is imported.
"""
import math
import numpy as np
from numba import njit
from scipy.stats import rankdata

from .drug_blind import row_pcc
from ..evaluation.validation import check


@njit
def _rbf_sorted(x, y):
    """Biased MMD², gamma=1, per gene. x and y are sorted down columns.

    exp(-(x-y)^2) = 2/sqrt(pi) integral exp(-2(x-t)^2) exp(-2(y-t)^2) dt.
    Accumulate signed kernel features for all observations, then square. With
    spacing 1/4, the infinite trapezoid kernel's relative alias bound is
    2 sum_{k>=1} exp(-4 pi² k²); truncate features beyond 18 grid steps.
    A sliding window avoids an allocation proportional to the score range.
    """
    n, genes=x.shape
    coeff=np.exp(-np.arange(19,dtype=np.float64)**2/8.)
    out=np.zeros(genes)
    for g in range(genes):
        buf=np.zeros(37)
        a=b=0
        prev=0
        total=0.
        for pos in range(2*n):
            if b==n or (a<n and x[a,g]<=y[b,g]):
                value=np.float64(x[a,g]); a+=1; sign=1.
            else:
                value=np.float64(y[b,g]); b+=1; sign=-1.
            center=round(value*4.)
            if pos and center!=prev:
                shift=min(37,center-prev)
                for k in range(shift):
                    total+=buf[k]*buf[k]
                for k in range(37-shift):
                    buf[k]=buf[k+shift]
                for k in range(37-shift,37):
                    buf[k]=0.
            prev=center
            delta=value-center*.25
            r=math.exp(delta); inv=1./r
            left=right=sign*math.exp(-2*delta*delta)
            buf[18]+=left
            for k in range(1,19):
                left*=inv; right*=r
                buf[18-k]+=left*coeff[k]
                buf[18+k]+=right*coeff[k]
        for k in range(37):
            total+=buf[k]*buf[k]
        out[g]=total*(.5/math.sqrt(math.pi))/(n*n)
    return out


def distribution(truth, pred, mmd=True):
    # Equal-mass empirical 1D Wasserstein = mean distance of sorted paired ranks.
    check(truth.shape==pred.shape and truth.ndim==2 and min(truth.shape)>0, 'empty or unpaired data')
    check(np.isfinite(truth).all() and np.isfinite(pred).all() and
          max(np.max(np.abs(truth)),np.max(np.abs(pred)))<1e12, 'invalid numeric range')
    dists=[]; kernels=[]
    for k in range(0,truth.shape[1],48):
        a,b=(np.sort(v[:,k:k+48].T,axis=1).T for v in (truth,pred))
        dists.extend(np.abs(np.subtract(a,b,dtype=np.float64)).mean(0))
        if mmd:
            kernels.extend(_rbf_sorted(a,b))
    return float(np.mean(dists)),float(np.mean(kernels)) if mmd else None


def _gene_r2(y, p):
    return float(np.mean(1.-np.square(y-p).sum(0)/(np.square(y-y.mean(0)).sum(0)+1e-8)))


def _precision(y,p,store):
    # Same tie convention as np.argsort on the original vectors, not a cutoff on values.
    order=np.argsort(y,axis=1); best=np.argsort(p,axis=1)
    for label,sign in [('pos',-1),('neg',1)]:
        mask=np.zeros_like(y,dtype=bool)
        np.put_along_axis(mask,order[:,::sign][:,:100],True,axis=1)
        hits=np.take_along_axis(mask,best[:,::sign][:,:100],axis=1)
        for k in (10,20,50,100):
            store[f'{label}_p{k}']=hits[:,:k].mean(1)


def _row_measures(y,p,ctrl,train_mean):
    err=np.square(y-p); mag=np.abs(y)
    w=mag.sum(1)+1e-8; mu=(y*mag).sum(1)/w; sse=(mag*err).sum(1)
    out=dict(pcc_deg=row_pcc(y,p),mse=err.mean(1),mae=np.abs(y-p).mean(1),wmse=sse/w,
             wr2=1.-sse/((mag*np.square(y-mu[:,None])).sum(1)+1e-8))
    out['rmse']=np.sqrt(out['mse']);out['l2']=out['rmse']*np.sqrt(y.shape[1])
    _precision(y,p,out)
    top=np.argsort(mag,axis=1)[:,-200:]
    for k in (50,100,200):
        u,v=(np.take_along_axis(a,top[:,-k:],axis=1) for a in (y,p))
        bad=(u.std(1)<1e-8)|(v.std(1)<1e-8)
        score=row_pcc(u.astype('f8'),v.astype('f8'),0.)
        score[bad]=0.
        out[f'pcc_top{k}_deg']=score
    yt,pt=y+ctrl,p+ctrl
    out['pcc_pert']=row_pcc(yt,pt)
    out['pcc_delta_pert']=row_pcc(yt-train_mean,pt-train_mean)
    for label,u,v in [('deg',y,p),('pert',yt,pt)]:
        a,b=rankdata(u,axis=1),rankdata(v,axis=1)
        rho=row_pcc(a,b,0.)
        rho[(np.ptp(a,axis=1)==0)|(np.ptp(b,axis=1)==0)]=np.nan
        out['spearman_'+label]=rho
    return out


def compute(y,p,ctrl,train_mean,drug):
    check(y.shape==p.shape==ctrl.shape and y.ndim==2 and y.shape[1]>=200 and
          train_mean.shape==(y.shape[1],) and drug.shape==(len(y),) and len(y)>0,'bad metric dimensions')
    check(all(np.isfinite(x).all() for x in (y,p,ctrl,train_mean)),'non-finite input')
    rows={}
    for i in range(0,len(y),512):
        sl=slice(i,i+512)
        batch=_row_measures(y[sl],p[sl],ctrl[sl],train_mean)
        for key,arr in batch.items():
            if key not in rows:
                rows[key]=np.empty(len(y),dtype=arr.dtype)
            rows[key][sl]=arr
    missing={k:int(np.isnan(a).sum()) for k,a in rows.items() if np.isnan(a).any()}
    result={k+'_mean':float(np.nanmean(a)) if np.isfinite(a).any() else None for k,a in rows.items()}
    groups=np.unique(drug,return_inverse=True)[1].ravel()
    result['per_drug_pcc_mean']=float(np.mean(np.bincount(groups,weights=rows['pcc_deg'])/np.bincount(groups)))
    result['r2_deg_mean']=_gene_r2(y,p)
    order=np.argsort(np.abs(y).mean(0))
    for k in (50,100,200):
        pick=order[-k:]
        result[f'r2_top{k}_deg_mean']=_gene_r2(y[:,pick],p[:,pick])
    result['wasserstein_deg_mean'],result['mmd_deg_mean']=distribution(y,p)
    yt,pt=y+ctrl,p+ctrl
    result['r2_pert_mean']=_gene_r2(yt,pt)
    result['wasserstein_pert_mean']=distribution(yt,pt,False)[0]
    check(len(result)==31 and all(v is None or math.isfinite(v) for v in result.values()),'invalid metric result')
    return result,rows,missing
