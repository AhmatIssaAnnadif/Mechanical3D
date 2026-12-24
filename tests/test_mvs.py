import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import torch
from mechanical3d.models.mvs import MechanicalMVS, lift_native
from mechanical3d.models.cost_regularizer import RegularizedVolume
from mechanical3d.models.depth_decoder import DepthDecoder
from mechanical3d.models.uncertainty import UncertaintyEstimator


def inputs(device='cpu',full=False,B=1):
    H,W,D=(192,256,32) if full else (32,48,5)
    images=torch.rand(B,3,3,H,W,device=device)
    support=torch.ones(B,3,1,H,W,dtype=torch.bool,device=device)
    support[:,0,:,:,:W//4]=False
    K=torch.eye(3,device=device).expand(B,3,3,3).clone()
    K[:,:,0,0]=W; K[:,:,1,1]=W; K[:,:,0,2]=(W-1)/2; K[:,:,1,2]=(H-1)/2
    R=torch.eye(3,device=device).expand_as(K).clone(); t=torch.zeros(B,3,3,device=device); t[:,1,0]=.1; t[:,2,0]=-.1
    d=torch.linspace(1.,.25,D,device=device).reciprocal().repeat(B,1)
    if B>1: d[1]*=2; t[1]*=2
    return dict(images=images,intrinsics=K,rotations=R,translations=t,depth_values=d,image_support=support)

class MVSTests(unittest.TestCase):
    def test_lift_exact(self):
        logits=torch.zeros(1,1,2,2,2,requires_grad=True)
        c=torch.tensor([[[[[1,0],[2,0]],[[0,0],[2,1]]]]],dtype=torch.int32)
        d=torch.tensor([[1.,3.]])
        b=DepthDecoder()(RegularizedVolume(logits,c>0,c),d)
        u=UncertaintyEstimator()(b,d,2); s=torch.ones(1,1,8,8,dtype=torch.bool); s[:,:,0,0]=False
        o=lift_native(b,u,s)
        self.assertFalse(o.valid[0,0,0,0]); self.assertFalse(o.valid[:,:,:4,4:].any())
        torch.testing.assert_close(o.depth[0,0,4:,0:4],torch.full((4,4),1.5))
        self.assertEqual(o.valid.sum().item(),47)
        self.assertTrue(torch.equal(o.uncertainty.valid,o.valid)); self.assertEqual(o.depth[~o.valid].count_nonzero().item(),0)
        o.depth.sum().backward(); self.assertTrue(torch.isfinite(logits.grad).all()); self.assertEqual(logits.grad[c==0].count_nonzero().item(),0)
    def integration(self,device,amp=False,full=False,B=1):
        torch.manual_seed(2026); model=MechanicalMVS().to(device); a=inputs(device,full,B)
        self.assertEqual(sum(p.numel() for p in model.parameters()),40241)
        with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
            o=model(**a); loss=(o.depth/a['depth_values'][:,-1,None,None,None]).sum()/o.valid.sum().clamp_min(1)
        H,W=a['images'].shape[-2:]; self.assertEqual(o.depth.shape,(B,1,H,W)); self.assertTrue(o.valid.any())
        self.assertTrue(torch.equal(o.valid,o.native.valid.repeat_interleave(4,-2).repeat_interleave(4,-1)&a['image_support'][:,0]))
        self.assertTrue(torch.equal(o.valid,o.uncertainty.valid)); self.assertEqual(o.native.probability.shape,(B,1,a['depth_values'].shape[1],H//4,W//4))
        for v in (o.depth,o.inverse_depth,o.uncertainty.normalized_entropy,o.uncertainty.relative_depth_std):
            self.assertEqual(v.dtype,torch.float32); self.assertTrue(torch.isfinite(v).all()); self.assertEqual(v[~o.valid].count_nonzero().item(),0)
        loss.backward()
        for module in (model.cnn,model.regularizer):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()),0)
        print(device,'integrated_mvs',amp,full,B,'OK',flush=True)
    def test_cpu(self): self.integration('cpu',B=2)
    def test_cpu_amp(self): self.integration('cpu',True)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda(self): self.integration('cuda')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_amp(self): self.integration('cuda',True,True)
    def test_full_resolution(self): self.integration('cpu',full=True)
    def test_permutation_and_no_support(self):
        torch.manual_seed(3); m=MechanicalMVS(); a=inputs()
        with torch.no_grad():
            o=m(**a); b={k:(v[:,[0,2,1]] if k!='depth_values' else v) for k,v in a.items()}; p=m(**b)
            torch.testing.assert_close(o.depth,p.depth,atol=1e-5,rtol=1e-5); self.assertTrue(torch.equal(o.valid,p.valid))
        a['image_support'][:,1:]=False; o=m(**a); self.assertFalse(o.valid.any()); self.assertEqual(o.depth.count_nonzero().item(),0)
        o.depth.sum().backward(); self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero()==0 for p in m.parameters()))
if __name__=='__main__': unittest.main()
