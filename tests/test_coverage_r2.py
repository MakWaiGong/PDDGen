"""Small explicit oracles for the structural-coverage experiment."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from itertools import combinations
from functools import reduce
from operator import or_

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
READY=all(find_spec(k) for k in ['numpy','scipy','torch','rdkit'])
if READY:
    import numpy as np
    import torch
    from coverage_index import matrix,similarities,summary_bits,load
    from coverage_curves import Track,distance,extract,fingerprint,next_leaders,union_curve,compare
    from coverage_search import State,SETTINGS,budget,generator,Elite,update_leaders


@unittest.skipUnless(READY,'model and chemistry dependencies')
class CoverageChecks(unittest.TestCase):
    def test_independent_unions_match_all_subsets_and_do_not_add_overlap(self):
        x=[0b101,0,0b011,0b011,0b110]; orders=np.array([np.arange(5),np.arange(5)[::-1]])
        result=union_curve(x,6,range(1,6),orders)
        for k in result:
            exact=np.mean([reduce(or_,v).bit_count()/6 for v in combinations(x,k)])
            self.assertAlmostEqual(result[k]['mean'],exact,places=13)
        self.assertEqual(result[5]['mean'],.5)
        self.assertEqual(union_curve([0,0],4,[1,2],None)[2]['mean'],0.)
        with self.assertRaises(ValueError):union_curve([1,2,3],2,[1,2],None)

    def test_fingerprint_boundaries_and_non_byte_offsets(self):
        bits=[[1,5],[5,7,8,10],[0,2,3,4,5]];refs=matrix(bits)
        scores=similarities(bits,refs.T.tocsr(),np.diff(refs.indptr).astype('f4'))
        self.assertAlmostEqual(scores[0,1],.2)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(distance(fingerprint(bits[i]),fingerprint(bits[j])),1-scores[i,j],places=6)
        vec=np.tile(scores[0],8)
        n=int.from_bytes(bytes.fromhex(summary_bits(vec,[.2])[0]),'little')
        self.assertEqual(extract(n,8,11),6)
        with self.assertRaises(ValueError):matrix([[],[1]])

    def test_replay_migration_and_lineage(self):
        archive={0:(2,'a'),1:(1,'a'),3:(5,'c'),4:(5,'d'),5:(4,None)}
        for p in (1,2,4):
            state=State(0,0,0); state.archive=[Elite(None,v[0],v[1],i,False) for i,v in archive.items()]
            expected=state.branch(p)
            actual=next_leaders([None]*p,archive,list(archive))
            self.assertEqual(actual,[e.index if e else None for e in expected.leaders]);self.assertEqual(state.leaders,[])
        t=Track(1,[.4]);t.add([0,0,0,[None],{'ok':1},[[0,[0,1],'m','s',1.,0]],['01']])
        t.add([0,0,1,[0],{'ok':1},[[1,[1,2],'b','x',2.,1]],['01']])
        t.add([0,0,2,[0],{'ok':1},[[2,[1,3],'c','y',.5,1]],['02']])
        r=t.snapshot({});self.assertEqual(r['max_depth'],1);self.assertEqual(r['occupied_rounds'],2)
        self.assertAlmostEqual(r['radius90'],2/3);self.assertEqual(t.masks,[3]);self.assertEqual(t.leaders,[2])
        with self.assertRaises(ValueError):t.add([0,0,3,[1],{'empty':1},[],['00']])

    def test_common_start_accounting_and_randomness(self):
        cfg=load(SETTINGS);v=budget(cfg)
        self.assertEqual(v['logical']-v['physical'],8*2*5*2048)
        cfg['joint']['feedback_rounds']=25
        with self.assertRaises(ValueError):budget(cfg)
        state=torch.get_rng_state();f=lambda n:torch.randn((64,4),generator=generator('cpu',['arm-pair',n]))
        self.assertTrue(torch.equal(f(0),f(0)));self.assertFalse(torch.equal(f(0),f(1)))
        self.assertTrue(torch.equal(torch.get_rng_state(),state))

    def test_never_impute_a_missing_leader(self):
        t=Track(1,[.4]);t.add([0,0,0,[None],{'empty':2},[],['00']]);t.add([0,0,2,[None],{'empty':2},[],['00']])
        r=t.snapshot({});self.assertIsNone(r['radius90']);self.assertIsNone(r['max_depth'])
        self.assertEqual(r['occupied_rounds'],0);self.assertEqual(r['scored'],0)
        self.assertEqual(compare([0.]*8)['sign_flip'],1.)


if __name__=='__main__':unittest.main()
