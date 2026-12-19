"""Small, independent CPU definitions. No downloads or real-data access."""
from pathlib import Path
from importlib.util import find_spec
import sys
import unittest
import struct
import hashlib
import zlib

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from dpb_assets import unpack

EXTRAS=all(find_spec(x) for x in ('numpy','numba','scipy','h5py','pandas'))
if EXTRAS:
    import numpy as np
    from scipy.stats import spearmanr, wasserstein_distance
    from pddgen.benchmarks.reference_metrics import compute, distribution
    from dpb_reference import compare_native, fit_mean
    from dpb_retrieval_reference import ordering, profile_order, signed_enrichment


class ArchiveValidation(unittest.TestCase):
    def test_member_rejects_wrong_digest_name_and_short_range(self):
        body=b'x'*1024; name='assets/a.npy'; comp=zlib.compress(body)[2:-4]
        raw=b'PK\x03\x04'+bytes(22)+struct.pack('<HH',len(name),0)+name.encode()+comp
        meta=dict(bytes=len(body),name=name,offset=0,end=len(raw),crc=zlib.crc32(body),compressed=len(comp))
        sha=hashlib.sha256(body).hexdigest()
        self.assertEqual(unpack(raw,meta,sha),body)
        for data,m,d in [(raw,meta,'0'*64),(raw,dict(meta,name='assets/b.npy'),sha),(raw[:-2],meta,sha)]:
            with self.assertRaises(ValueError):
                unpack(data,m,d)


@unittest.skipUnless(EXTRAS,'reference extras not installed')
class ReferenceMetrics(unittest.TestCase):
    def test_rbf_against_explicit_pairwise_and_wasserstein(self):
        rng=np.random.default_rng(407)
        for scale in (0.,.001,.4,1.,2.,100.,3e5):
            a=rng.normal(size=(63,9))*scale;b=np.round(rng.normal(size=a.shape)*scale,3)
            a[0]=.125;b[1]=-.125;a[1]=a[2]
            w,m=distribution(a,b)
            def kernel(x,y):
                return np.exp(-np.square(x[:,None,:]-y[None,:,:])).mean()
            self.assertAlmostEqual(m,kernel(a,a)+kernel(b,b)-2*kernel(a,b),places=12)
            self.assertAlmostEqual(w,np.mean([wasserstein_distance(x,y) for x,y in zip(a.T,b.T)]),places=9)
            self.assertLess(abs(distribution(a,a)[1]),1e-14)

    def test_reference_definitions_ties_and_macro(self):
        rng=np.random.default_rng(913); y,p,c=rng.normal(size=(3,11,242)).round(1).astype('f4')
        p[1]=0.;drug=np.array([1,1,1,1,2,2,3,3,3,4,5])
        got,rows,missing=compute(y,p,c,np.ones(242),drug)
        self.assertEqual(len(got),31);self.assertEqual(missing,{'spearman_deg':1})
        self.assertAlmostEqual(rows['spearman_deg'][0],spearmanr(y[0],p[0]).statistic)
        self.assertEqual(rows['pcc_top50_deg'][1],0.)
        self.assertAlmostEqual(got['per_drug_pcc_mean'],np.mean([rows['pcc_deg'][drug==d].mean() for d in set(drug)]))
        self.assertAlmostEqual(got['rmse_mean'],np.sqrt(np.mean((y-p)**2,1)).mean())
        self.assertAlmostEqual(rows['pos_p20'][0],len(set(np.argsort(y[0])[-100:]) & set(np.argsort(p[0])[-20:]))/20)
        self.assertAlmostEqual(rows['neg_p10'][0],len(set(np.argsort(y[0])[:100]) & set(np.argsort(p[0])[:10]))/10)
        self.assertAlmostEqual(got['r2_pert_mean'],np.mean(1-((y+c-(p+c))**2).sum(0)/(((y+c)-(y+c).mean(0))**2).sum(0)),places=6)

    def test_reject_bad_dimensions_and_nonfinite(self):
        a=np.ones((6,240));d=np.arange(6)
        with self.assertRaises(ValueError):
            compute(a,a[1:],a,a[0],d)
        a[-1,0]=np.nan
        with self.assertRaises(ValueError):
            compute(a,a,a,a[0],d)

    def test_mean_uses_only_fit_rows(self):
        values=np.array([[1.,2.],[3.,0.],[2.,4.],[np.nan,np.nan]])
        mean,groups=fit_mean(np.arange(3),np.array([1,1,2,3]),np.zeros_like(values),values,True)
        np.testing.assert_array_equal(mean,[2.,2.]);np.testing.assert_array_equal(groups[1],[2.,1.])
        self.assertNotIn(3,groups)

    def test_gate_does_not_hide_discrepancies(self):
        official={key:{'folds':[.2]*5} for key in ('pcc_deg_mean','mmd_deg_mean')}
        sample=dict(pcc_deg_mean=.2,mmd_deg_mean=.13)
        self.assertEqual(set(compare_native(sample,official,3)),{'mmd_deg_mean'})
        with self.assertRaises(ValueError):compare_native(dict(sample,pcc_deg_mean=.21),official,3)

    def test_signed_rank_direction_and_ties(self):
        x=np.arange(500,dtype='f8'); pred=np.stack([x,-x,x*0])
        obs=signed_enrichment(x,*profile_order(pred))
        np.testing.assert_allclose(obs,[1,-1,0])
        rng=np.random.default_rng(0);p=rng.normal(size=(14,500));lib=[11,9,6,0,3,4,8];snapshot=profile_order(p[lib])
        first=ordering(x,lib,p,snapshot,False)
        p[1]=np.nan
        second=ordering(x,lib,p,snapshot,False)
        for m in first:np.testing.assert_array_equal(first[m][0],second[m][0])
        self.assertEqual(set(ordering(x,lib,None,snapshot,True)),{'rank_ks'})
