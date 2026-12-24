import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import torch
from mechanical3d.models.depth_decoder import DepthDecoder
from mechanical3d.models.cost_regularizer import RegularizedVolume, CostRegularizer3D
from mechanical3d.models.cost_volume import MaskedCostVolume
from mechanical3d.models.feature_extractor import MultiScaleFeatureExtractor


class DecoderTests(unittest.TestCase):
    def exact(self, device):
        # Four pixels: uniform pair, single plane, all-invalid, extreme logits.
        x=torch.tensor([[0.,float('nan'),9.,1000.],[0.,2.,9.,-1000.],[100.,500.,9.,0.]],device=device).reshape(1,1,3,1,4).requires_grad_()
        m=torch.tensor([[1,0,0,1],[1,1,0,1],[0,0,0,0]],device=device,dtype=torch.bool).reshape_as(x)
        d=torch.tensor([[1.,2.,4.]],device=device)
        dec=DepthDecoder()
        a=dec(RegularizedVolume(x,m,m.int()),d)
        torch.testing.assert_close(a.depth.flatten(),torch.tensor([4/3,2.,0.,1.],device=device))
        torch.testing.assert_close(a.inverse_depth.flatten(),torch.tensor([.75,.5,0.,1.],device=device))
        torch.testing.assert_close(a.probability.sum(2),a.valid.float())
        self.assertTrue(torch.equal(a.valid,m.any(2)))
        self.assertTrue(torch.equal(a.hypothesis_valid,m))
        self.assertEqual(a.probability[~m].count_nonzero().item(),0)
        a.depth.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[~m].count_nonzero().item(),0)
        self.assertGreater(x.grad.abs().sum().item(),0)
        print(device,'exact_inverse_regression_extremes_and_invalid_gradients OK',flush=True)
        # Entire batch element invalid, no NaNs or gradients.
        y=torch.randn(2,1,3,2,2,device=device,requires_grad=True)
        mask=torch.ones_like(y,dtype=torch.bool); mask[1]=False
        a=dec(RegularizedVolume(y,mask,mask.int()),torch.tensor([[1.,2.,4.],[2.,3.,5.]],device=device))
        self.assertEqual(a.depth[1].count_nonzero().item(),0)
        self.assertEqual(a.probability[1].count_nonzero().item(),0)
        (a.depth.sum()+a.probability.square().sum()).backward()
        self.assertTrue(torch.isfinite(y.grad).all()); self.assertEqual(y.grad[1].count_nonzero().item(),0)
        print(device,'empty_batch_and_distinct_depth_planes OK',flush=True)
        with self.assertRaises(ValueError): dec(RegularizedVolume(x,m,m.int()),d.flip(1))
        with self.assertRaises(ValueError): dec(RegularizedVolume(x,m,m.int()),d*0)
        with self.assertRaises(ValueError): dec(RegularizedVolume(x,m,torch.zeros_like(m,dtype=torch.int32)),d)
        with self.assertRaises(ValueError): dec(RegularizedVolume(x.detach().masked_fill(m,float('nan')),m,m.int()),d)

    def integration(self,device,amp=False,full=False):
        torch.manual_seed(2026)
        H,W,D=(192,256,32) if full else (32,48,5)
        cnn=MultiScaleFeatureExtractor().to(device); reg=CostRegularizer3D().to(device)
        images=torch.rand(1,3,3,H,W,device=device)
        support=torch.ones(1,3,1,H,W,dtype=torch.bool,device=device); support[:,0,:,:,:W//4]=False
        K=torch.eye(3,device=device).expand(1,3,3,3).clone()
        K[:,:,0,0]=W; K[:,:,1,1]=W; K[:,:,0,2]=(W-1)/2; K[:,:,1,2]=(H-1)/2
        R=torch.eye(3,device=device).expand_as(K).clone()
        t=torch.zeros(1,3,3,device=device); t[:,1,0]=.1; t[:,2,0]=-.1
        d=torch.linspace(1.,.25,D,device=device).reciprocal().unsqueeze(0)
        with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
            a=reg(MaskedCostVolume()(cnn(images,support,K)['fused'],R,t,d))
            b=DepthDecoder()(a,d)
            loss=b.inverse_depth.sum()/b.valid.sum().clamp_min(1)
        self.assertEqual(b.depth.shape,(1,1,H//4,W//4)); self.assertEqual(b.depth.dtype,torch.float32)
        self.assertTrue(b.valid.any()); self.assertTrue(torch.equal(b.valid,a.valid.any(2)))
        self.assertTrue(torch.isfinite(b.depth).all()); torch.testing.assert_close(b.probability.sum(2),b.valid.float())
        self.assertEqual(b.depth[~b.valid].count_nonzero().item(),0)
        self.assertTrue(((b.depth[b.valid]>=1-1e-5)&(b.depth[b.valid]<=4+1e-5)).all())
        loss.backward()
        for net,names in ((cnn,('half_stage','quarter_stage','eighth_stage','fusion')),(reg,('stem','context1','context2','head'))):
            for p in net.parameters(): self.assertIsNotNone(p.grad); self.assertTrue(torch.isfinite(p.grad).all())
            for name in names: self.assertGreater(sum(p.grad.abs().sum().item() for p in getattr(net,name).parameters()),0)
        print(device,'decoder_end_to_end_gradient', 'amp='+str(amp),'full='+str(full),'OK',flush=True)

    def test_cpu(self): self.exact('cpu'); self.integration('cpu')
    def test_cpu_amp(self): self.integration('cpu',True)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda(self): self.exact('cuda'); self.integration('cuda')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_amp(self): self.integration('cuda',True)
    def test_full_resolution(self): self.integration('cpu',full=True)

if __name__=='__main__': unittest.main()
