import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from mechanical3d.training.losses import (supervised_depth_loss,smoothness_loss,consistency_pair,source_depth_values,training_objective)
from mechanical3d.models.mvs import MechanicalMVS
from test_mvs import inputs

class LossTests(unittest.TestCase):
    def exact(self,device):
        z=torch.tensor([[[[2.,4.,0.,3.]]]],device=device,requires_grad=True)
        t=torch.tensor([[[[1.,2.,float('nan'),2.]]]],device=device)
        m=torch.tensor([[[[True,True,False,True]]]],device=device)
        w=torch.tensor([[[[.5,0.,0.,0.]]]],device=device)
        s=supervised_depth_loss(z,m,t,w); self.assertAlmostEqual(s.value.item(),.95,places=6); self.assertEqual(s.count.item(),1); self.assertEqual(s.denominator.item(),.5)
        s.value.backward(); self.assertTrue(torch.isfinite(z.grad).all()); self.assertEqual(z.grad[...,1:].count_nonzero().item(),0)
        self.assertAlmostEqual(supervised_depth_loss(z*5,m,t*5,w).value.item(),s.value.item(),places=6)
        empty=supervised_depth_loss(z,m,t,w*0); self.assertEqual(empty.value.item(),0)
        q=torch.tensor([[[[1.,2.],[1.,2.]]]],device=device,requires_grad=True); mask=torch.ones_like(q,dtype=torch.bool)
        rgb=torch.zeros(1,3,2,2,device=device); a=smoothness_loss(q,mask,rgb)
        self.assertAlmostEqual(a.value.item(),1/3,places=6); rgb[:,:,:,1]=1; b=smoothness_loss(q,mask,rgb); self.assertLess(b.value.item(),a.value.item()/1000)
        torch.testing.assert_close(smoothness_loss(q*7,mask,rgb).value,b.value)
        self.assertEqual(smoothness_loss(q,~mask,rgb).value.item(),0)
        a.value.backward(); self.assertGreater(q.grad.abs().sum().item(),0)
        print(device,'supervision_exact_fractional_weights_empty_scale_and_smoothness_edges OK',flush=True)
        B,H,W=1,5,6; K=torch.eye(3,device=device)[None]; R=K.clone(); tr=torch.zeros(B,3,device=device); ts=tr.clone(); ts[:,0]=.5; ts[:,2]=1
        zr=torch.full((B,1,H,W),2.,device=device,requires_grad=True); zs=torch.full_like(zr,3.,requires_grad=True); m=torch.ones_like(zr,dtype=torch.bool)
        def pair(a,b,m1=m,m2=m,shift=ts): return consistency_pair(a,m1,b,m2,K,R,tr,K,R,shift)
        p=pair(zr,zs); self.assertGreater(p.count.item(),0); self.assertLess(p.value.item(),1e-10)
        p=pair(zr,zs*1.2); self.assertGreater(p.value.item(),0); p.value.backward(); self.assertGreater(zr.grad.abs().sum().item(),0); self.assertGreater(zs.grad.abs().sum().item(),0)
        torch.testing.assert_close(pair(zr*7,zs*8.4,shift=ts*7).value,p.value,atol=1e-6,rtol=1e-6)
        self.assertEqual(pair(zr,zs,m2=~m).count.item(),0)
        self.assertEqual(pair(zr,zs,shift=torch.tensor([[0.,0.,-4.]],device=device)).count.item(),0)
        # A half-pixel translation forces both neighbors into the sample footprint.
        m2=m.clone(); m2[:,:,:,2]=False
        p=pair(zr,zr,m2=m2,shift=torch.tensor([[1.,0.,0.]],device=device)); self.assertEqual(p.count.item(),H*(W-3))
        print(device,'geometry_exact_axial_translation_scale_both_gradients_and_masks OK',flush=True)
    def integration(self,device,amp=False,full=False):
        torch.manual_seed(2026); model=MechanicalMVS().to(device); a=inputs(device,full,B=1)
        d,e=source_depth_values(a,1); self.assertTrue(e.all()); self.assertTrue((d.diff(dim=1)>0).all()); self.assertLessEqual(d.min().item(),a['depth_values'].min().item()); self.assertGreaterEqual(d.max().item(),a['depth_values'].max().item())
        h,w=a['images'].shape[-2:]; target=torch.full((1,1,h,w),1.8,device=device); weight=a['image_support'][:,0].float()
        with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
            loss,terms,o,pairs=training_objective(model,a,target,weight)
        self.assertTrue(torch.isfinite(loss)); self.assertEqual(loss.dtype,torch.float32); self.assertTrue(all(t.count.item()>0 for t in terms.values())); self.assertEqual(len(pairs),2)
        loss.backward(); self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())); self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters()),0)
        print(device,'integrated_training_losses',amp,full,{k:float(v.value.detach()) for k,v in terms.items()},flush=True)
    def test_cpu(self): self.exact('cpu'); self.integration('cpu')
    def test_cpu_amp(self): self.integration('cpu',True)
    def test_full_resolution(self): self.integration('cpu',False,True)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda(self): self.exact('cuda'); self.integration('cuda')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_amp(self): self.integration('cuda',True,True)
if __name__=='__main__': unittest.main()
