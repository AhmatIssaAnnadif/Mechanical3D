import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import torch
from mechanical3d.models.feature_extractor import FeatureLevel, MultiScaleFeatureExtractor
from mechanical3d.models.cost_volume import MaskedCostVolume


def setup(device,B=1,V=3,C=2,H=8,W=12):
    f=torch.rand(B,V,C,H,W,device=device)
    m=torch.ones(B,V,1,H,W,device=device,dtype=torch.bool)
    K=torch.eye(3,device=device).expand(B,V,3,3).clone()
    R=K.clone(); t=torch.zeros(B,V,3,device=device)
    d=torch.tensor([1.,2.,4.],device=device).expand(B,-1).clone()
    return f,m,K,R,t,d


class CostTests(unittest.TestCase):
    def checks(self,device):
        net=MaskedCostVolume()
        f,m,K,R,t,d=setup(device,B=2)
        f[:,0]=1; f[:,1]=3; f[:,2]=5
        m[:,2,:,:, :6]=False; m[:,1,:,:, :3]=False
        f.requires_grad_()
        a=net(FeatureLevel(f,m,K),R,t,d)
        self.assertEqual(a.volume.shape,(2,3,3,8,12))
        self.assertEqual(a.source_count.dtype,torch.int32)
        self.assertTrue((a.source_count[:,:,:,:,:3]==0).all())
        self.assertTrue((a.source_count[:,:,:,:,3:6]==1).all())
        self.assertTrue((a.source_count[:,:,:,:,6:]==2).all())
        expected=torch.zeros_like(a.volume); expected[:,:2,:,:,3:6]=4; expected[:,:2,:,:,6:]=10
        expected[:,2,:,:,3:6]=.5; expected[:,2,:,:,6:]=1
        torch.testing.assert_close(a.volume,expected)
        self.assertTrue(torch.equal(a.valid,a.source_count>0))
        perm=[0,2,1]
        b=net(FeatureLevel(f[:,perm],m[:,perm],K[:,perm]),R[:,perm],t[:,perm],d)
        torch.testing.assert_close(a.volume,b.volume)
        a.volume.sum().backward()
        self.assertTrue(torch.isfinite(f.grad).all())
        self.assertEqual(f.grad[:,0,:,:,:3].count_nonzero().item(),0)
        self.assertEqual(f.grad[:,1,:,:,:3].count_nonzero().item(),0)
        self.assertEqual(f.grad[:,2,:,:,:6].count_nonzero().item(),0)
        self.assertGreater(f.grad.abs().sum().item(),0)
        print(device,'masked_exact_cost_counts_permutation_gradients OK',flush=True)
        f,m,K,R,t,d=setup(device)
        m[:,1:]=False; f.requires_grad_()
        a=net(FeatureLevel(f,m,K),R,t,d)
        self.assertFalse(a.valid.any()); self.assertEqual(a.volume.count_nonzero().item(),0)
        a.volume.sum().backward(); self.assertEqual(f.grad.count_nonzero().item(),0)
        m[:]=True; m[:,0]=False
        self.assertFalse(net(FeatureLevel(f,m,K),R,t,d).valid.any())
        print(device,'all_invalid_and_reference_mask OK',flush=True)
        # f_src(x+1)=f_ref(x), baseline translation +2, f=1 -> Z=2.
        f,m,K,R,t,d=setup(device,V=2,C=1)
        ramp=torch.arange(12,device=device,dtype=torch.float32)
        f[:,0]=ramp; f[:,1]=ramp-1; t[:,1,0]=2
        a=net(FeatureLevel(f,m,K),R,t,d)
        costs=a.volume[0,0,:,3,4]
        torch.testing.assert_close(costs,torch.tensor([1.,0.,.25],device=device),atol=1e-5,rtol=1e-5)
        self.assertEqual(costs.argmin().item(),1)
        print(device,'known_depth_minimum OK',flush=True)
        with self.assertRaises(ValueError): net(FeatureLevel(f,m,K),R,t,d.flip(-1))

    def integration(self,device,amp=False):
        cnn=MultiScaleFeatureExtractor().to(device)
        f,m,K,R,t,d=setup(device,C=3,H=32,W=48)
        K[:,:,0,0]=30; K[:,:,1,1]=30; K[:,:,0,2]=23.5; K[:,:,1,2]=15.5
        t[:,1,0]=.1; t[:,2,0]=-.1
        with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16 if device=='cuda' else torch.bfloat16):
            a=MaskedCostVolume()(cnn(f,m,K)['fused'],R,t,d)
            loss=a.volume[:,:-1].mean()
        self.assertEqual(a.volume.dtype,torch.float32)
        self.assertEqual(a.volume.shape,(1,17,3,8,12))
        self.assertTrue(torch.isfinite(a.volume).all()); self.assertTrue(a.valid.any())
        loss.backward()
        for p in cnn.parameters(): self.assertIsNotNone(p.grad); self.assertTrue(torch.isfinite(p.grad).all())
        for stage in ('half_stage','quarter_stage','eighth_stage','fusion'):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in getattr(cnn,stage).parameters()),0)
        print(device,'cnn_cost_gradient amp='+str(amp),'OK',flush=True)

    def test_cpu(self): self.checks('cpu'); self.integration('cpu')
    def test_cpu_amp(self): self.integration('cpu',True)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda(self): self.checks('cuda'); self.integration('cuda')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_amp(self): self.integration('cuda',True)
    def test_full_resolution(self):
        f,m,K,R,t,d=setup('cpu',C=3,H=192,W=256)
        d=torch.linspace(1,4,32).unsqueeze(0)
        with torch.no_grad():
            a=MaskedCostVolume()(MultiScaleFeatureExtractor()(f,m,K)['fused'],R,t,d)
        self.assertEqual(a.volume.shape,(1,17,32,48,64)); self.assertTrue(a.valid.all())
        self.assertTrue(torch.isfinite(a.volume).all())

if __name__=='__main__': unittest.main()
