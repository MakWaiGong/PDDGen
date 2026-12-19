"""Independent replay and negative controls for the development run."""
from importlib.util import find_spec
import unittest

EXTRAS=all(find_spec(k) for k in ('torch','rdkit','numpy','scipy'))
if EXTRAS:
    import numpy as np
    import torch
    from pddgen.benchmarks.response_function import projected_gain_numpy
    from pddgen.benchmarks.response_generation import paired_delta, rerank, verify_row
    from pddgen.models.response_function import interaction_basis, interaction_gain


@unittest.skipUnless(EXTRAS,'requires benchmark extras')
class ScoreTests(unittest.TestCase):
    def test_two_implementations_agree_when_rank_deficient(self):
        ij=np.array([(i,j) for i in range(5) for j in range(4) if (i+j)%5!=0]+[(7,8)])
        i,j=ij.T
        rng=np.random.default_rng(42)
        a,b=rng.normal(size=(2,len(i),9))
        q=interaction_basis(torch.from_numpy(i),torch.from_numpy(j))
        oracle=interaction_gain(q,torch.from_numpy(a),torch.from_numpy(b))
        self.assertAlmostEqual(float(oracle),float(projected_gain_numpy(i,j,a,b)),places=12)
        altered=b+(i-j)[:,None]
        self.assertAlmostEqual(float(oracle),float(projected_gain_numpy(i,j,a,altered)),places=12)

    def test_independent_top_k_prioritizes_distinct_nonempty_scaffolds(self):
        row=[dict(status='ok',rmse=err,scaffold=s) for err,s in [(0,None),(1,'b'),(1,'b'),(2,'c')]]
        self.assertEqual(rerank(row,4),[1,3,0,2])
        self.assertEqual(rerank([{'status':'empty'}],3),[])

    def test_wrong_attempts_or_scoring_missing(self):
        row=dict(attempts=[dict(raw=None,status='empty')],arm='M6',rounds=[dict(
            end=1,scored=0,active=0,effective=None,distinct_scaffolds=0)])
        cfg=dict(round_size=1,attempts=1,top_k=1)
        self.assertIsNone(verify_row(row,set(),50,cfg,0)['top_proxy'])
        with self.assertRaises(ValueError):verify_row(row,set(),50,dict(cfg,attempts=2),0)
        row['attempts'][0]['rmse']=0.
        with self.assertRaises(ValueError):verify_row(row,set(),50,cfg,0)

    def test_pairs_require_all_seeds_and_full_top_k(self):
        def record(x):return dict(unique=3,scaffolds=2,top_proxy=x)
        rows={(a,s):[record(a),record(None if a==1 and s==2 else a),record(a)]
              for a in (1,2) for s in (1,2)}
        delta=paired_delta(rows,1,2,{'seeds':[1,2]},['a','b','c'])
        self.assertEqual(delta['unique']['n'],3)
        self.assertEqual(delta['top_proxy']['n'],2)
        self.assertEqual(delta['top_proxy']['mean'],-1.)
