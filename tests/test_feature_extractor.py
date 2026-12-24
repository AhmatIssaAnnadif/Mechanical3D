import sys
from pathlib import Path
import unittest
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mechanical3d.models.feature_extractor import MultiScaleFeatureExtractor
from mechanical3d.geometry.plane_sweep import plane_sweep_warp


def inputs(device, B=2,V=3,H=64,W=80):
    x=torch.rand(B,V,3,H,W,device=device)
    m=torch.ones(B,V,1,H,W,device=device,dtype=torch.bool)
    m[0,0,:,:9,:]=False
    K=torch.tensor([[70.,0.,(W-1)/2],[0.,65.,(H-1)/2],[0.,0.,1.]],device=device).expand(B,V,3,3).clone()
    return x,m,K


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(min(4,torch.get_num_threads()))

    def exercise(self,device):
        torch.manual_seed(19)
        net=MultiScaleFeatureExtractor().to(device)
        x,m,K=inputs(device)
        x.requires_grad_()
        levels=net(x,m,K)
        for name,c,s in [('half',16,2),('quarter',24,4),('eighth',32,8),('fused',16,4)]:
            l=levels[name]
            self.assertEqual(l.features.shape,(2,3,c,64//s,80//s))
            expected=F.avg_pool2d(m.reshape(6,1,64,80).float(),s,s).reshape_as(l.support)==1
            self.assertTrue(torch.equal(l.support,expected))
            A=K.new_tensor([[1/s,0,(1/s-1)/2],[0,1/s,(1/s-1)/2],[0,0,1]])
            torch.testing.assert_close(l.intrinsics,A@K)
            self.assertEqual(l.intrinsics.dtype,torch.float32)
            self.assertTrue(torch.isfinite(l.features).all().item())
            self.assertEqual(l.features.masked_select(~l.support.expand_as(l.features)).count_nonzero().item(),0)
        print(device,'multiscale_shapes_support_intrinsics OK',flush=True)
        with torch.no_grad():
            perm=[2,0,1]
            out=net(x[:,perm],m[:,perm],K[:,perm])
            torch.testing.assert_close(out['fused'].features,levels['fused'].features[:,perm],atol=3e-5,rtol=3e-5)
            modified=x.detach().masked_fill(~m,1000)
            torch.testing.assert_close(net(modified,m,K)['fused'].features,levels['fused'].features)
            xx=x[:1,:1].expand(-1,3,-1,-1,-1); mm=m[:1,:1].expand(-1,3,-1,-1,-1)
            same=net(xx,mm,K[:1])['fused'].features
            torch.testing.assert_close(same[:,0],same[:,1])
            empty=net(x,torch.zeros_like(m),K)
            self.assertTrue(all(l.features.count_nonzero().item()==0 for l in empty.values()))
        print(device,'shared_weights_permutation_padding_empty OK',flush=True)
        l=levels['fused']; B=2
        R=torch.eye(3,device=device).expand(B,3,3)
        t=torch.zeros(B,3,device=device); ts=t.clone(); ts[:,0]=.03
        d=torch.tensor([.6,.8,1.2],device=device).expand(B,-1)
        w,valid=plane_sweep_warp(l.features[:,1].float(),l.intrinsics[:,0],R,t,l.intrinsics[:,1],R,ts,d,l.support[:,1],l.support[:,0])
        self.assertTrue(valid.any().item())
        loss=w.square().mean(); loss.backward()
        for name,p in net.named_parameters():
            self.assertIsNotNone(p.grad,name); self.assertTrue(torch.isfinite(p.grad).all().item(),name)
        for stage in (net.half_stage,net.quarter_stage,net.eighth_stage,net.fusion):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in stage.parameters()),0)
        self.assertGreater(x.grad.abs().sum().item(),0)
        self.assertEqual(x.grad.masked_select(~m.expand_as(x)).count_nonzero().item(),0)
        print(device,'plane_sweep_to_all_cnn_stages_gradient OK',flush=True)

    def test_cpu(self): self.exercise('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda(self): self.exercise('cuda')

    def test_invalid_shapes(self):
        net=MultiScaleFeatureExtractor(); x,m,K=inputs('cpu')
        for args in [(x[...,1:],m[...,1:],K),(x,m.float(),K),(x,m,K.double()),(x[:,:,0],m,K)]:
            with self.assertRaises(ValueError): net(*args)

    def test_loader_resolution(self):
        net=MultiScaleFeatureExtractor(); x,m,K=inputs('cpu',1,3,192,256)
        with torch.no_grad(): l=net(x,m,K)['fused']
        self.assertEqual(l.features.shape,(1,3,16,48,64))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_amp(self):
        net=MultiScaleFeatureExtractor().cuda(); x,m,K=inputs('cuda',1)
        with torch.autocast('cuda',dtype=torch.float16): l=net(x,m,K)['fused']
        self.assertEqual(l.intrinsics.dtype,torch.float32)
        self.assertTrue(torch.isfinite(l.features).all().item())
        l.features.float().square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in net.parameters()))

if __name__=='__main__': unittest.main()
