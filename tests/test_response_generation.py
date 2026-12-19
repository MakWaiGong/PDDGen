import unittest
from importlib.util import find_spec
from unittest.mock import patch

EXTRAS = all(find_spec(x) for x in ('torch','numpy','rdkit'))
if EXTRAS:
    import torch
    from pddgen.training import response_generation as rg
    from pddgen.models.response_function import PanelModel, ResponseHead
    from pddgen.models.molecule import MoleculeVAE


@unittest.skipUnless(EXTRAS,'requires model and chemistry extras')
class PilotTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state,torch.get_rng_state());torch.manual_seed(12)
        self.cfg=dict(temperature=.75,attempts=8,initial=4,round_size=4,top_k=2,radius=.4,
                      seeds=[2,3],islands=[1,2],prior_steps=2)

    def test_budget_rejects_unequal_or_unbounded(self):
        rg.validate_budget(self.cfg)
        for invalid in [dict(islands=[3]),dict(islands=[1,1]),dict(attempts=9),dict(attempts=512),dict(initial=8)]:
            with self.assertRaises(ValueError):rg.validate_budget(dict(self.cfg,**invalid))

    def test_prompt_fields_and_hidden_repeat(self):
        rows=[dict(replicate='rep1',dose_nm=5,time_h=2,baseline=[2,0],treatment_ids_sha256=str(i),
                   parent_id='secret',observed=[i,1]) for i in range(3)]
        a=rg.public_queries(rows,5)
        b=rg.public_queries(rows+[dict(replicate='rep2')],5)
        self.assertEqual(a,b);self.assertNotIn('secret',str(a))
        for j,item in enumerate(a):self.assertNotEqual(item['other'],j)

    def test_attempts_and_exact_parent_accounting(self):
        v=MoleculeVAE(3,8,20);head=ResponseHead(3,2,2,5,3,'M5');head.bind(torch.randn(3,3))
        model=PanelModel(v,head,torch.eye(2),torch.ones(2,2),torch.eye(2),torch.tensor(1.)).eval()
        params=(torch.eye(2),torch.eye(2),torch.zeros(2,3),torch.ones(2,3),torch.tensor([1,0]))
        def fake(vae,z,**kw):return ['CO','OC',None,'C1CC1']*2
        with patch.object(rg.grammar,'generate',side_effect=fake) as decode:
            rows=rg.trial(model,params,self.cfg,2,'M8_2',2,{'CO'})
            self.assertEqual(decode.call_count,2)
        for row in rows:
            self.assertEqual([t['status'] for t in row['attempts']],['ok','duplicate','empty','ok',
                                                                    'duplicate','duplicate','empty','duplicate'])
            self.assertEqual(row['rounds'][0]['effective'],2.)
            self.assertEqual(row['rounds'][1]['effective'],None)
            self.assertEqual(sorted(t['rank'] for t in row['attempts'] if 'rank' in t),[1,2])

    def test_initial_pool_and_swap(self):
        head=ResponseHead(3,2,2,5,3,'M5');head.bind(torch.randn(3,3))
        model=PanelModel(MoleculeVAE(3,8,20),head,torch.eye(2),torch.ones(2,2),torch.eye(2),torch.tensor(1.))
        params=(torch.eye(2),torch.eye(2),torch.arange(6).view(2,3),torch.ones(2,3),torch.tensor([1,0]))
        starts=[]
        for arm,n in [('M7',0),('M8_2',2),('M7_swap',0)]:
            with patch.object(rg.grammar,'generate',return_value=[None]*8) as decode:
                rg.trial(model,params,self.cfg,3,arm,n,set())
                starts.append(decode.call_args_list[0].args[1])
        torch.testing.assert_close(starts[0],starts[1]);self.assertFalse(torch.equal(starts[1],starts[2]))
