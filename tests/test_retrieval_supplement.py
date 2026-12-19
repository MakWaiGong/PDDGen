"""Toy counterexamples plus an explicit read-only verification of the sealed local run."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
EXTRAS = all(find_spec(m) for m in ('numpy','numba','pandas','scipy','h5py','rdkit'))
if EXTRAS:
    import numpy as np
    from scipy.stats import spearmanr
    import retrieval_supplement as s
    import v1_diagnostics as d


@unittest.skipUnless(EXTRAS, 'scientific evaluation environment required')
class Supplement(unittest.TestCase):
    def test_centered_tied_ranks_and_per_gene_monotone_transform(self):
        x = np.array([[0,3,2,3,1,3],[5,5,2,3,0,1]])
        v = s.centered_ranks(x)
        self.assertAlmostEqual(float(v[0]@v[1]), spearmanr(*x).statistic)
        np.testing.assert_array_equal(v,s.centered_ranks(np.exp(x)))
        for bad in (np.ones_like(x), x.astype(float)*np.nan):
            with self.assertRaises(ValueError): s.centered_ranks(bad)

    def test_ties_follow_candidate_order_and_never_choose_other_rows(self):
        lib = [5,2,7,6,0,1]; ids,tied=s.top5(lib,np.zeros(6))
        self.assertEqual((ids.tolist(),tied),(lib[:5],1))
        for row in ([5,2,7,6,5],[5,2,7,6,4],[5,2,7,6]):
            with self.assertRaises(ValueError): s.validate_top(np.array([row]),[(8,lib)])

    def test_role_exclusion(self):
        ids=np.arange(12); ys=np.full((12,4),np.nan);ys[0]=1.
        r=s.prior.query_deltas([(0,list(range(1,12)))],ids,ys,np.zeros_like(ys),ids)
        np.testing.assert_array_equal(r,np.ones((1,4)))
        with self.assertRaises(ValueError):
            s.prior.query_deltas([(0,list(range(11)))],ids,ys,np.zeros_like(ys),ids)

    def test_no_raw_distance_for_logits(self):
        y=np.array([np.arange(230)**a for a in range(1,7)],dtype=float)
        ranks=s.centered_ranks(y)
        vals=s.common_scores('CIGER',list(range(6)),y,y[0],ranks[0],ranks,None)
        self.assertEqual(set(vals),{'rho'})
        with self.assertRaises(ValueError):
            s.common_scores('MeanAll',list(range(6)),y,y[0],ranks[0],ranks,None)

    def test_endpoint_uses_observations(self):
        y = np.array([[1.,0.],[1.,1.],[2.,0.],[0.,-1.],[-2.,0.],[1.,1.]])
        v = s.matched_metric(y,[0],np.array([[1,2,3,4,5]]))
        self.assertAlmostEqual(v[0],2**.5/5)

    def test_unequal_block_sizes_and_singleton(self):
        y=np.array([[0.],[0.],[0.]])
        r=d.split_mse(y,np.array([[1.],[3.],[4.]]),np.array([0,0,1]))
        self.assertAlmostEqual(r['mse'],26/3)
        self.assertAlmostEqual(r['block_mean'],8)
        self.assertAlmostEqual(r['within'],2/3)
        with self.assertRaises(ValueError): d.split_mse(y,y,np.array([0,2,2]))


def ks_slow(q, pred):
    # Empirical CDF difference evaluated after all equal scores, not the vectorized walk.
    vals, bins, size = np.unique(-pred,return_inverse=True,return_counts=True)
    order = np.argsort(q,kind='stable')
    def one(hits):
        a=np.cumsum(np.bincount(bins[hits],minlength=len(vals)))
        diffs = len(pred)*a - len(hits)*np.cumsum(size)
        lo,hi=diffs.min(),diffs.max()
        return hi if hi>-lo else lo if hi<-lo else 0
    up,down=one(order[-100:]),one(order[:100])
    return int(up-down) if up*down<0 else 0


def verify_real():
    if not __debug__ or not EXTRAS: raise RuntimeError('assertions and scientific environment required')
    data,hashes,pinned=s.inputs();releases=s.prior.releases()
    assert s.file_hash(s.OUT/'locked.json')=='57b56ac1937b2f3b1be372812f4aaf81331405ff1e7d56541a8c6f98a9704709'
    assert s.file_hash(s.OUT/'summary.json')=='75c86d283f86d26c4c28ca44efbd2ecaeab0622f7fa5cdb18a68c55ca57b80dc'
    assert s.file_hash(d.OUT/'summary.json')=='8f986ba4a2fd036884676e7c3d7aedc70be60883a0404013be5437a9fa714870'
    diag=s.load(d.OUT/'summary.json'); summary=s.load(s.OUT/'summary.json'); lock=s.load(s.OUT/'locked.json')
    assert lock['code']==s.file_hash(s.__file__)==diag['retrieval_code'] and diag['code']==s.file_hash(d.__file__)
    n=probes=0
    for f in range(5):
        plan,ix,_=s.roles(data,hashes,f)
        query=np.array([q for q,_ in plan]); n+=len(query)
        native=np.load(s.prior.STORE/(releases['PRnet',f]['ground_truth']['sha256']+'.npy'),mmap_mode='r',allow_pickle=False)[query]
        y=(data['treated'][ix]-data['control'][ix]).astype('f8'); unit=y/np.linalg.norm(y,axis=1)[:,None]
        path=s.OUT/f'choices_{f}.npz';scores=s.OUT/f'scored_{f}.npz'
        assert s.file_hash(path)==lock['folds'][f]['choices'] and s.file_hash(scores)==summary['files'][f]['scored']
        with np.load(path,allow_pickle=False) as c, np.load(scores,allow_pickle=False) as r:
            assert np.array_equal(query,c['queries']) and np.array_equal(query,r['queries'])
            expected=np.array([unit[q]@unit[lib].mean(0) for q,lib in plan])
            np.testing.assert_allclose(expected,r['expected_random'],atol=2e-13,rtol=0)
            assert len(c.files)==28
            for k in c.files:
                if k=='queries':continue
                picks=c[k];s.validate_top(picks,plan)
                check=np.einsum('ij,ij->i',unit[query],unit[picks].mean(1))
                np.testing.assert_allclose(check,r[k],atol=2e-13,rtol=0)
                assert abs(float(check.mean())-summary['results'][k]['folds'][f])<2e-13
            for name in ('CIGER','PRnet','PertDiT','XPert','PDDGen'):
                pred,_=s.predictors(name,f,releases,hashes,ix,data,pinned)
                for j in [0,len(plan)//2,len(plan)-1]:
                    q,lib=plan[j]; x=pred[lib].astype('f8'); z=native[j].astype('f8')
                    values={'rho': [spearmanr(y[q],v).statistic for v in x]}
                    if name in s.NORMALIZED:
                        values.update(rank_ks=[ks_slow(y[q],v) for v in x],native_rank_ks=[ks_slow(z,v) for v in x],
                                      native_mse=[-np.linalg.norm(z-v) for v in x],
                                      native_cosine=[z@v/(np.linalg.norm(z)*np.linalg.norm(v)) for v in x])
                    for rule,val in values.items():
                        chosen=sorted(range(len(lib)),key=lambda i:-val[i])[:5]
                        assert c[name+'__'+rule][j].tolist()==[lib[i] for i in chosen],(f,j,name,rule)
                        probes+=1
        groups={}
        for i,row in enumerate(data['control'][ix]): groups.setdefault(row.tobytes(),[]).append(i)
        for name in d.ARMS:
            p,_=s.predictors(name,f,releases,hashes,ix,data,pinned);e=p-y
            shared=sum(len(ids)*np.mean(e[ids].mean(0)**2) for ids in groups.values())/len(e)
            row=diag['response']['folds'][f]['scores'][name]
            assert abs(shared-row['block_mean'])<1e-11 and abs((e**2).mean()-shared-row['within'])<1e-11
    assert n==4058 and probes==195
    print('Verified', n*27, 'query-level supplementary outcomes,', probes, 'sampled rankings and 30 fold error splits')


if __name__=='__main__':
    if sys.argv[1:]==['--verify-real']: verify_real()
    else: unittest.main()
