"""Offline tests of numeric GPS transfer. No unpickling and no upstream imports."""
import hashlib
import sys
import unittest
from pathlib import Path
from importlib.util import find_spec
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from gps_assets import verify, RAW, LINES

READY=all(find_spec(m) for m in ('numpy','pandas','scipy','rdkit'))
if READY:
    import numpy as np
    import gps_reference as gps


class Assets(unittest.TestCase):
    def test_git_blob(self):
        b=b'123'; expected=hashlib.sha1(b'blob 3\0'+b).hexdigest()
        self.assertEqual(verify(b,expected,3),hashlib.sha256(b).hexdigest())
        for bad in (b'234',b'1234'):
            with self.assertRaises(ValueError):verify(bad,expected,3)


@unittest.skipUnless(READY,'reference environment missing')
class Scoring(unittest.TestCase):
    def test_threshold_and_class_order(self):
        scores=np.array([[.950,.05,0],[0,0,1],[.94999,.05,.00001],[0,1,0]])
        np.testing.assert_equal(gps.call_classes(scores),[-1,1,0,0])

    def test_source_ks_formula(self):
        self.assertEqual(gps.ks([2],20),0.)
        np.testing.assert_allclose(gps.ks([2,4,5],10),.5)
        np.testing.assert_allclose(gps.ks([9,8,7],10),-.7)
        self.assertEqual(gps.ks([1,3],4),-.25)

    def test_desired_direction_and_unsupported_profile(self):
        direction=np.array([-1.]*14+[1.]*6)
        calls=np.stack([direction,-direction,np.zeros(20)])
        z,audit=gps.z_rges(calls,direction)
        self.assertGreater(z[0],0.);self.assertLess(z[1],0.);self.assertAlmostEqual(z[2],0.)
        self.assertEqual(audit['supported_profiles'],2)

    @unittest.skipUnless((RAW/'receipt.json').exists(),'official bytes are not staged')
    def test_reader_never_invokes_pickle_or_torch_load(self):
        with patch('pickle.load',side_effect=AssertionError),patch('pickle.loads',side_effect=AssertionError):
            for name in LINES:
                self.assertEqual(tuple(x.shape for x in gps.model0(name)),gps.SHAPES)
        with patch.object(gps,'MODELS',['0'*64]*4),patch('pickletools.genops',side_effect=AssertionError):
            with self.assertRaises(ValueError):gps.model0(LINES[0])

    @unittest.skipUnless((ROOT/'runs/baseline_gps_v1/summary.json').exists(),'live score not available')
    def test_gps_repeated_inference_and_independent_scores(self):
        from scipy.stats import spearmanr
        _,pub,manifest,_=gps.locked_inputs(); out=gps.DEST
        labels=gps.load(ROOT/gps.CASE/'private.json');self.assertEqual(gps.digest(labels),manifest['private'])
        stored=gps.load(out/'decisions.json');summary=gps.load(out/'summary.json')
        self.assertEqual(gps.file_hash(out/'decisions.json'),summary['decision_sha256'])
        pred,info=gps.profile(pub['library'],(RAW/'panel.csv').read_text(encoding='utf8').splitlines())
        with np.load(out/'probabilities.npz',allow_pickle=False) as z:np.testing.assert_array_equal(z['med'],pred)
        self.assertEqual(stored['record'],info)
        seen=set(labels['validation_parents'])|{r['parent_id'] for r in labels['training']}
        for target in ('complete','unseen'):
            selected=np.array([target=='complete' or p not in seen for p in pub['library']]); names=np.array(pub['library'])[selected]
            truth=np.asarray([x['selectivity'] for x in labels['library']])[selected]
            yes=truth>=pub['config']['threshold_log10']
            for key in gps.METHODS:
                a=np.array(stored['methods'][key][0]['scores'])[selected]
                top=np.lexsort((names,-a))[:5];cmp=a[yes,None]-a[~yes]
                vals=np.array([yes[top].mean()/yes.mean(),yes[top].mean(),(cmp>0).mean()+.5*(cmp==0).mean(),
                               spearmanr(a,truth).statistic]);items=summary['screening'][target][key]
                np.testing.assert_allclose(vals,[items[k] for k in ('enrichment_at_k','hit_rate_at_k','sensitivity_auroc',
                                                                  'selectivity_spearman')],atol=1e-12)
