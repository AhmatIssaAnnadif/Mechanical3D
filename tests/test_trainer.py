import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from mechanical3d.models.mvs import MechanicalMVS
from mechanical3d.training.trainer import Trainer,DEFAULTS
from test_mvs import inputs

class TrainerTests(unittest.TestCase):
    def batches(self):
        torch.manual_seed(27); a=inputs(); h,w=a['images'].shape[-2:]
        a['depth_ref_pseudo']=torch.full((1,1,h,w),1.8); a['supervision_weight']=a['image_support'][:,0].float()
        b={**a,'depth_ref_pseudo':a['depth_ref_pseudo']*1.1}; empty={**a,'supervision_weight':torch.zeros_like(a['supervision_weight'])}; return a,b,empty
    def check(self,device,amp):
        a,b,e=self.batches(); torch.manual_seed(2026); m=MechanicalMVS().to(device); tr=Trainer(m,amp=amp)
        init={k:v.clone() for k,v in m.state_dict().items()}; r=tr.train_window([e,e]); self.assertFalse(r['updated']); self.assertEqual(tr.steps,0); self.assertTrue(all(torch.equal(v,init[k]) for k,v in m.state_dict().items()))
        r=tr.train_window([a,e]); self.assertTrue(r['updated']); self.assertEqual(r['accepted'],1); self.assertTrue(any(not torch.equal(v,init[k]) for k,v in m.state_dict().items()))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'local.pt'; tr.save(p,{'unit':1}); tr.train_window([a,b]); expected={k:v.clone() for k,v in m.state_dict().items()}
            new=Trainer(MechanicalMVS().to(device),amp=amp)
            with self.assertRaises(ValueError): new.restore(p,{'unit':2})
            new.restore(p,{'unit':1}); self.assertEqual(new.steps,1); self.assertEqual(new.empty,3); self.assertEqual(new.windows,2)
            rr=new.train_window([a,b]); self.assertTrue(rr['updated']); self.assertEqual(new.steps,2); self.assertEqual(new.microbatches,6)
            for k,v in new.model.state_dict().items(): torch.testing.assert_close(v,expected[k],atol=3e-6,rtol=3e-4)
    def test_cpu(self): self.check('cpu',False)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_amp(self): self.check('cuda',True)
    def test_partial_and_empty_normalization(self):
        a,b,e=self.batches(); torch.manual_seed(2026); m=MechanicalMVS(); n=MechanicalMVS(); n.load_state_dict(m.state_dict()); t=Trainer(m); u=Trainer(n); t.train_window([a,e]); u.train_window([a]);
        for x,y in zip(m.parameters(),n.parameters()): torch.testing.assert_close(x,y,atol=1e-7,rtol=1e-6)
if __name__=='__main__': unittest.main()
