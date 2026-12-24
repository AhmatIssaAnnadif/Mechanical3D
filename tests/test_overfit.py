import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from mechanical3d.training.overfit import depth_metrics,summarize,assess
class OverfitTests(unittest.TestCase):
    def test_exact_metrics(self):
        z=torch.tensor([[[[2.,1.,0.]]]]); y=torch.tensor([[[[1.,1.,3.]]]]); w=torch.tensor([[[[.5,1.,1.]]]]); valid=z>0
        r=depth_metrics(z,valid,y,w)
        self.assertAlmostEqual(r['absrel'],.5); self.assertAlmostEqual(r['weighted_absrel'],1/3); self.assertAlmostEqual(r['coverage'],2/3); self.assertAlmostEqual(r['delta_125'],.5)
        self.assertAlmostEqual(r['supervised'],.95/3,places=6)
        with self.assertRaises(ValueError): depth_metrics(z,torch.zeros_like(valid),y,w)
    def test_gate(self):
        a={'supervised':.1,'absrel':.2}; self.assertTrue(assess(a,{'supervised':.06,'absrel':.16})['passed']); self.assertFalse(assess(a,{'supervised':.06,'absrel':.19})['passed']); self.assertFalse(assess({'supervised':0.,'absrel':0.},{'supervised':0.,'absrel':0.})['passed'])
    def test_macro(self):
        z=torch.ones(1,1,1,2); w=z.clone(); a=depth_metrics(z,z.bool(),z,w); b=depth_metrics(z*2,z.bool(),z,w); self.assertAlmostEqual(summarize([a,b])['absrel'],.5)
if __name__=='__main__': unittest.main()
