import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import torch
from mechanical3d.models.cost_regularizer import CostRegularizer3D
from mechanical3d.models.cost_volume import CostVolume, MaskedCostVolume
from mechanical3d.models.feature_extractor import MultiScaleFeatureExtractor


class RegularizerTests(unittest.TestCase):
    def checks(self, device):
        torch.manual_seed(2026)
        net = CostRegularizer3D().to(device)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 7185)
        x = torch.rand(2,17,5,8,12,device=device,requires_grad=True)
        m = torch.rand(2,1,5,8,12,device=device)>.4
        m[1] = False
        count = m.int()
        a = net(CostVolume(x,m,count))
        self.assertEqual(a.logits.shape,m.shape)
        self.assertEqual(a.logits.dtype,torch.float32)
        self.assertTrue(torch.isfinite(a.logits).all())
        self.assertTrue(torch.equal(a.valid,m))
        self.assertTrue(torch.equal(a.source_count,count))
        self.assertEqual(a.logits.masked_select(~m).count_nonzero().item(),0)
        y=x.detach().masked_fill(~m,1234.)
        torch.testing.assert_close(a.logits,net(CostVolume(y,m,count)).logits)
        a.logits.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad.masked_select(~m.expand_as(x)).count_nonzero().item(),0)
        self.assertGreater(x.grad.abs().sum().item(),0)
        self.assertGreater(a.logits[m].std().item(),0)
        print(device,'mask_preserved_invalid_values_ignored_zero_gradient OK',flush=True)
        empty=torch.zeros_like(m)
        net.zero_grad(set_to_none=True)
        a=net(CostVolume(x,empty,empty.int()))
        self.assertFalse(a.valid.any())
        self.assertEqual(a.logits.count_nonzero().item(),0)
        a.logits.sum().backward()
        for p in net.parameters():
            self.assertIsNotNone(p.grad)
            self.assertEqual(p.grad.count_nonzero().item(),0)
        print(device,'all_invalid_finite_zero_gradients OK',flush=True)
        with self.assertRaises(ValueError): net(CostVolume(x,m,empty.int()))
        with self.assertRaises(ValueError): net(CostVolume(x[:,:16],m,count))

    def integration(self,device,amp=False,full=False):
        torch.manual_seed(2026)
        H,W,D=(192,256,32) if full else (32,48,5)
        cnn=MultiScaleFeatureExtractor().to(device)
        reg=CostRegularizer3D().to(device)
        x=torch.rand(1,3,3,H,W,device=device)
        m=torch.ones(1,3,1,H,W,dtype=torch.bool,device=device)
        m[:,0,:,:,:W//4]=False
        K=torch.eye(3,device=device).expand(1,3,3,3).clone()
        K[:,:,0,0]=W; K[:,:,1,1]=W; K[:,:,0,2]=(W-1)/2; K[:,:,1,2]=(H-1)/2
        R=torch.eye(3,device=device).expand_as(K).clone()
        t=torch.zeros(1,3,3,device=device); t[:,1,0]=.1; t[:,2,0]=-.1
        d=torch.linspace(1,4,D,device=device).unsqueeze(0)
        with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
            a=MaskedCostVolume()(cnn(x,m,K)['fused'],R,t,d)
            b=reg(a)
            loss=b.logits.square().sum()/b.valid.sum().clamp_min(1)
        self.assertEqual(b.logits.shape,(1,1,D,H//4,W//4))
        self.assertTrue(torch.equal(a.valid,b.valid)); self.assertTrue(b.valid.any())
        self.assertTrue(torch.isfinite(b.logits).all())
        loss.backward()
        for net in (cnn,reg):
            for p in net.parameters():
                self.assertIsNotNone(p.grad); self.assertTrue(torch.isfinite(p.grad).all())
        for net,names in ((cnn,('half_stage','quarter_stage','eighth_stage','fusion')),(reg,('stem','context1','context2','head'))):
            for name in names:
                self.assertGreater(sum(p.grad.abs().sum().item() for p in getattr(net,name).parameters()),0)
        print(device,'end_to_end_gradient', 'amp='+str(amp),'full='+str(full),'OK',flush=True)

    def test_cpu(self): self.checks('cpu'); self.integration('cpu')
    def test_cpu_amp(self): self.integration('cpu',True)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda(self): self.checks('cuda'); self.integration('cuda')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_amp(self): self.integration('cuda',True)
    def test_full_resolution(self): self.integration('cpu',full=True)

if __name__=='__main__': unittest.main()
