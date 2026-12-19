"""Local tests: training-only centering, missing panels, projection and public queries."""
import unittest
from importlib.util import find_spec

EXTRAS = all(find_spec(x) for x in ('torch','numpy'))
if EXTRAS:
    import torch
    from pddgen.models.response_function import PanelModel, ResponseHead, residual, interaction_basis, interaction_gain
    from pddgen.training.response_function import Design, function_objective


def rows():
    items = []
    for i in range(6):
        for c in range(3):
            for r in range(2):
                if (i,c,r) == (1,0,1) or (i,c)==(3,2):
                    continue
                items.append(dict(parent_id=str(i),context_id=str(c),replicate=f'rep{r+1}',
                                  scaffold_id=str(i),replicate_group=f'{i}/{c}',baseline=[1.,0.],
                                  cell_id='line',batch='b',dose_nm=c+1,time_h=24,
                                  observed=[1.+i*c, float(r+i)]))
    return items


@unittest.skipUnless(EXTRAS,'optional model dependencies')
class ResponseTests(unittest.TestCase):
    def setUp(self):
        rng=torch.get_rng_state();self.addCleanup(torch.set_rng_state,rng);torch.manual_seed(29)

    def test_missing_and_double_centered(self):
        d=Design(rows(),'cpu'); self.assertEqual((d.n_groups,len(d.pairs)),(17,16))
        self.assertAlmostEqual(d.weights.sum().item(),1.,places=6)
        i,c=d.i[d.reps[:,0]],d.c[d.reps[:,0]]
        xy=torch.stack([i+c,2*c-i],dim=1).double()
        torch.testing.assert_close(residual(d.q,xy),torch.zeros_like(xy))
        y=d.paired(d.delta).double()
        self.assertGreater(interaction_gain(d.q,y,y).item(),0)
        self.assertLess(interaction_gain(d.q,y,-y).item(),0)
        self.assertAlmostEqual(interaction_gain(d.q,y,xy).item(),0)
        with self.assertRaises(ValueError):Design(rows()+[rows()[0]],'cpu')
        with self.assertRaises(ValueError):interaction_basis(torch.arange(3),torch.arange(3))

    def test_training_only_reference_and_singular_geometry(self):
        h=ResponseHead(3,7,4,5,6,'M4').double()
        z=torch.randn(9,3,dtype=torch.double)
        with self.assertRaises(ValueError):h(z)
        with torch.no_grad():
            h.main.weight.normal_();h.output.weight.normal_();h.output.weight[:,0].zero_()
        h.bind(z[:5]); x=h(z[5:]);torch.testing.assert_close(x[:1],h(z[5:6]))
        torch.testing.assert_close(h(z[:5]).mean(0),torch.zeros(4,7,dtype=torch.double))
        torch.testing.assert_close(h.basis().mean(0),torch.zeros(7,6,dtype=torch.double))
        coord=h.coordinates(z[5:],0.3)
        torch.testing.assert_close(torch.cdist(coord,coord),torch.cdist(x.flatten(1),x.flatten(1))*0.3/(28**.5))

    def test_scaffold_oof_does_not_use_own_group(self):
        orig=rows();changed=rows()
        for r in changed:
            if r['parent_id']=='2':r['observed'][0]+=1000
        a,b=Design(orig,'cpu'),Design(changed,'cpu')
        aa,bb=a.background()[0],b.background()[0]
        torch.testing.assert_close(aa[a.i==2],bb[b.i==2]);self.assertFalse(torch.equal(aa,bb))

    def test_query_boundaries_and_active_interaction(self):
        d=Design(rows(),'cpu');oof,ref=d.background();z=torch.randn(6,3)
        cfg=dict(interaction_weight=1.,shrink=.05)
        grads=[]
        for arm in ['M3','M4']:
            torch.manual_seed(19);h=ResponseHead(3,2,3,5,4,arm);m=PanelModel(None,h,*ref)
            ctx=m.context(d.x,d.dt); self.assertTrue(torch.equal(ctx.argmax(-1),d.c))
            with self.assertRaises(ValueError):m.context(d.x,d.dt+100)
            function_objective(m,d,z,oof,cfg).backward(); grads.append(h.output.weight.grad)
            h.bind(z); self.assertEqual(m.response(ctx[:1],z).shape,(6,2))
            with self.assertRaises(ValueError):m.response(ctx[:1]*0.,z)
        self.assertGreater((grads[1]-grads[0]).norm().item(),1.e-7)

    def test_equal_control_tie_rejected(self):
        h=ResponseHead(2,3,2,4,3,'M2'); x=torch.zeros(2,3); t=torch.ones(2,2)
        m=PanelModel(None,h,x,t,x,torch.tensor(1.))
        with self.assertRaises(ValueError):m.context(x,t)
