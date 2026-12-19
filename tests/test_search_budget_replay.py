from pathlib import Path
from importlib.util import find_spec
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
EXTRAS=all(find_spec(k) for k in ('numpy','rdkit','h5py','pandas'))
if EXTRAS:
    import numpy as np
    import search_budget_replay as s


@unittest.skipUnless(EXTRAS,'offline catalogue dependencies required')
class Replay(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(37)
        self.z=self.rng.normal(size=(31,10)); self.p=self.rng.normal(size=(31,4))
        self.scaffold={i: i%7 for i in range(30)}

    def arms(self,n):
        lib=list(range(n));q=self.p[30];budget=24 if n>=24 else 9
        paths=np.full((5,6,24),-1);selections=np.full((5,6,6,3),-1)
        for a,seed in enumerate(s.SEEDS):
            old=s.ref.closed_choices(q,lib,seed,self.z,self.scaffold,self.p.__getitem__,s.ref.decisions)
            for j,(name,(start,width)) in enumerate(s.ARMS.items()):
                log=[]
                def lookup(i):
                    log.append(i)
                    return float(np.square(self.p[i]-q).mean())
                visited,top=s.trace(lib,seed,self.z,self.scaffold,lookup,start,width,budget)
                self.assertEqual(visited,log)
                if j<3:
                    v=old['independent' if j==0 else name]
                    self.assertEqual(visited[:9],v['attempts']);self.assertEqual(top[2],v['selected'])
                paths[a,j,:budget]=visited;selections[a,j,:len(top)]=top
        return lib,paths,selections

    def test_trace_and_endpoints(self):
        lib,paths,sel=self.arms(29)
        m,full=s.evaluate_query(30,lib,self.p,self.scaffold,paths,sel,[0,1,2])
        self.assertTrue((m[:,:,:,0]<=m[:,:,:,2]).all())
        self.assertTrue((np.diff(m[:,:,:,2],axis=2)>=0).all())
        self.assertTrue((m[:,:,:,2]<=full[2]).all())
        for i in range(6):
            for k in range(6):
                np.testing.assert_allclose(m[0,i,k,:2],s.ref.score_selected(30,sel[0,i,k],self.p,self.scaffold,.1))

    def test_partial_cohort(self):
        lib,paths,sel=self.arms(18)
        m,_=s.evaluate_query(30,lib,self.p,self.scaffold,paths,sel,[0,1,2])
        self.assertTrue(np.isnan(m[:,:,3:]).all() and np.isfinite(m[:,:,:3]).all())

    def test_lookahead_and_bad_starts_rejected(self):
        lib,paths,sel=self.arms(25)
        bad=sel.copy();bad[2,4,0,0]=paths[2,4,10]
        with self.assertRaises(ValueError):s.check_choices(paths,bad,[0,1,2],lib)
        paths[0,4,3],paths[0,4,4]=paths[0,4,4],paths[0,4,3]
        with self.assertRaises(ValueError):s.check_choices(paths,sel,[0,1,2],lib)


if __name__=='__main__':unittest.main()
