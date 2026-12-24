import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import torch
from mechanical3d.models.uncertainty import UncertaintyEstimator
from mechanical3d.models.depth_decoder import DepthDecoder
from mechanical3d.models.cost_regularizer import RegularizedVolume, CostRegularizer3D
from mechanical3d.models.cost_volume import MaskedCostVolume
from mechanical3d.models.feature_extractor import MultiScaleFeatureExtractor

class UncertaintyTests(unittest.TestCase):
    def exact(self,device):
        # uniform pair, singleton, empty, peaked pair
        x=torch.tensor([[0.,3.,9.,1000.],[0.,5.,9.,-1000.],[9.,9.,9.,0.]],device=device).reshape(1,1,3,1,4).requires_grad_()
        c=torch.tensor([[1,0,0,2],[2,1,0,1],[0,0,0,0]],device=device,dtype=torch.int32).reshape_as(x)
        m=c>0; d=torch.tensor([[1.,3.,5.]],device=device)
        b=DepthDecoder()(RegularizedVolume(x,m,c),d); est=UncertaintyEstimator(); a=est(b,d,2)
        def close(v,expected): torch.testing.assert_close(v.flatten(),torch.tensor(expected,device=device,dtype=v.dtype))
        close(a.normalized_entropy,[1,0,0,0]); close(a.peak_probability,[.5,1,0,1]); close(a.relative_depth_std,[.5,0,0,0]); close(a.expected_source_fraction,[.75,.5,0,1]); close(a.supported_hypothesis_fraction,[2/3,1/3,0,2/3]); close(a.supported_hypothesis_count,[2,1,0,2]); close(a.singleton,[False,True,False,False]); close(a.valid,[True,True,False,True])
        scaled=est(DepthDecoder()(RegularizedVolume(x,m,c),100*d),100*d,2)
        torch.testing.assert_close(a.relative_depth_std,scaled.relative_depth_std)
        (a.normalized_entropy.sum()+a.relative_depth_std.sum()+a.expected_source_fraction.sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all()); self.assertEqual(x.grad[~m].count_nonzero().item(),0); self.assertGreater(x.grad.abs().sum().item(),0)
        with self.assertRaises(ValueError): est(b,d,1)
        with self.assertRaises(ValueError): est(b,d.flip(1),2)
        # Fully unsupported input; gradients zero, no NaNs.
        y=torch.randn(2,1,3,2,2,device=device,requires_grad=True); zero=torch.zeros_like(y,dtype=torch.int32); planes=d.expand(2,-1)
        q=est(DepthDecoder()(RegularizedVolume(y,zero.bool(),zero),planes),planes,2)
        loss=q.normalized_entropy.sum()+q.relative_depth_std.sum()+q.peak_probability.sum()+q.expected_source_fraction.sum()
        self.assertEqual(loss.item(),0); loss.backward(); self.assertTrue(torch.isfinite(y.grad).all()); self.assertEqual(y.grad.count_nonzero().item(),0)
        print(device,'exact_uncertainty_singleton_empty_scale_gradients OK',flush=True)

    def integration(self,device,amp=False,full=False):
        torch.manual_seed(2026); H,W,D=(192,256,32) if full else (32,48,5)
        cnn=MultiScaleFeatureExtractor().to(device); reg=CostRegularizer3D().to(device)
        images=torch.rand(1,3,3,H,W,device=device); support=torch.ones(1,3,1,H,W,dtype=torch.bool,device=device); support[:,0,:,:,:W//4]=False
        K=torch.eye(3,device=device).expand(1,3,3,3).clone(); K[:,:,0,0]=W; K[:,:,1,1]=W; K[:,:,0,2]=(W-1)/2; K[:,:,1,2]=(H-1)/2
        R=torch.eye(3,device=device).expand_as(K).clone(); t=torch.zeros(1,3,3,device=device); t[:,1,0]=.1; t[:,2,0]=-.1
        d=torch.linspace(1.,.25,D,device=device).reciprocal().unsqueeze(0)
        with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
            b=DepthDecoder()(reg(MaskedCostVolume()(cnn(images,support,K)['fused'],R,t,d)),d)
            a=UncertaintyEstimator()(b,d,2)
            loss=(a.normalized_entropy+a.relative_depth_std+a.expected_source_fraction).sum()/a.valid.sum().clamp_min(1)
        self.assertTrue(torch.equal(a.valid,b.valid)); self.assertTrue(a.valid.any()); self.assertEqual(a.normalized_entropy.shape,(1,1,H//4,W//4))
        for v in (a.normalized_entropy,a.peak_probability,a.relative_depth_std,a.expected_source_fraction,a.supported_hypothesis_fraction):
            self.assertEqual(v.dtype,torch.float32); self.assertTrue(torch.isfinite(v).all()); self.assertEqual(v[~a.valid].count_nonzero().item(),0)
        loss.backward()
        for net,names in ((cnn,('half_stage','quarter_stage','eighth_stage','fusion')),(reg,('stem','context1','context2','head'))):
            for p in net.parameters(): self.assertIsNotNone(p.grad); self.assertTrue(torch.isfinite(p.grad).all())
            for name in names: self.assertGreater(sum(p.grad.abs().sum().item() for p in getattr(net,name).parameters()),0)
        print(device,'uncertainty_end_to_end_gradient',amp,full,'OK',flush=True)
    def test_cpu(self): self.exact('cpu'); self.integration('cpu')
    def test_cpu_amp(self): self.integration('cpu',True)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda(self): self.exact('cuda'); self.integration('cuda')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_amp(self): self.integration('cuda',True)
    def test_full_resolution(self): self.integration('cpu',full=True)
if __name__=='__main__': unittest.main()
