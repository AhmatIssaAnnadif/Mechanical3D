"""Synthetic regression tests for the geometry module."""
import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mechanical3d.geometry.plane_sweep import plane_sweep_warp, resize_intrinsics, require

def run_tests(device):
    dtype=torch.float32
    B,H,W=2,7,11
    y,x=torch.meshgrid(torch.arange(H,device=device,dtype=dtype),torch.arange(W,device=device,dtype=dtype),indexing='ij')
    # Two coordinate ramps and distinct sample intensities to detect mixing.
    source=torch.stack((x,y,x+2*y))[None].repeat(B,1,1,1)
    source[1]+=100
    K=torch.tensor([[8.,0.,5.],[0.,8.,3.],[0.,0.,1.]],device=device,dtype=dtype)[None].repeat(B,1,1)
    R=torch.eye(3,device=device,dtype=dtype)[None].repeat(B,1,1)
    t=torch.zeros(B,3,device=device,dtype=dtype)
    d=torch.tensor([[2.,4.,8.],[2.,4.,8.]],device=device,dtype=dtype)
    results={}
    def check(name,ok,error=None):
        require(bool(ok), 'FAILED: '+name)
        results[name]={'passed':True,**({'max_abs_error':float(error)} if error is not None else {})}
        print(device,name,'OK',flush=True)
    def warp(Ks=K,Rs=R,ts=t,src=source,depth=d,ss=None,rr=None,Kr=K,Rr=R,tr=t):
        return plane_sweep_warp(src,Kr,Rr,tr,Ks,Rs,ts,depth,ss,rr)
    out,m=warp()
    err=(out-source[:,:,None]).abs().max().item()
    check('identity_all_planes_and_batch',m.all().item() and err<3e-5,err)
    ts=t.clone(); ts[0,0]=.5; ts[1,0]=-.5
    out,m=warp(ts=ts)
    expected_u=x[None,None]+K[:,0,0,None,None,None]*ts[:,0,None,None,None]/d[:,:,None,None]
    expected_v=y[None,None].expand_as(expected_u)
    expected_m=(expected_u>=0)&(expected_u<=W-1)
    bias=torch.tensor([0.,100.],device=device)[:,None,None,None]
    expected=torch.stack((expected_u+bias,expected_v+bias,expected_u+2*expected_v+bias),dim=1)
    err=(out-expected).abs().masked_select(m.expand_as(out)).max().item()
    check('signed_translation_and_inverse_depth_disparity',torch.equal(m[:,0],expected_m) and err<3e-5,err)
    # Independent scalar projection through world coordinates, nontrivial
    # rotations, translations, and different source intrinsics.
    angle=torch.tensor(.16,device=device); c,s=torch.cos(angle),torch.sin(angle)
    Rs=R.clone(); Rs[:,0,0]=c; Rs[:,0,2]=s; Rs[:,2,0]=-s; Rs[:,2,2]=c
    Rr=Rs.transpose(1,2).contiguous(); tr=t.clone();tr[:,0]=.15;tr[:,2]=.2
    ts=t.clone();ts[:,1]=.1;Ks=K.clone();Ks[:,0,0]=7.;Ks[:,1,2]=2.5
    out,m=warp(Ks=Ks,Rs=Rs,ts=ts,Rr=Rr,tr=tr)
    errs=[]; expected_count=0
    for b in range(B):
        for j in range(d.shape[1]):
            for yy,xx in ((1,3),(3,5),(4,6)):
                p=torch.tensor([float(xx),float(yy),1.],device=device)
                xr=torch.linalg.inv(K[b])@p*d[b,j]
                world=Rr[b].T@(xr-tr[b]); xs=Rs[b]@world+ts[b]
                q=Ks[b]@xs; uv=q[:2]/q[2]
                if xs[2]>0 and 0<=uv[0]<=W-1 and 0<=uv[1]<=H-1:
                    expected_count+=1
                    require(m[b,0,j,yy,xx].item(),'Scalar projection unexpectedly masked')
                    expected=torch.stack((uv[0],uv[1],uv[0]+2*uv[1]))+100*b
                    errs.append((out[b,:,j,yy,xx]-expected).abs().max().item())
    check('world_to_camera_rotations_and_distinct_intrinsics',expected_count>0 and max(errs)<4e-5,max(errs))
    ts=t.clone();ts[:,2]=-20
    out,m=warp(ts=ts)
    check('behind_camera_rejected',not m.any().item() and torch.count_nonzero(out).item()==0)
    ts=t.clone();ts[:,0]=100
    out,m=warp(ts=ts)
    check('out_of_frame_rejected',not m.any().item() and torch.count_nonzero(out).item()==0)
    ss=torch.ones(B,1,H,W,dtype=torch.bool,device=device);ss[:,:,3,5]=False
    rr=torch.ones_like(ss);rr[:,:,1,2]=False
    out,m=warp(ss=ss,rr=rr)
    expected=(ss&rr)[:,:,None].expand_as(m)
    check('support_masks_identity',torch.equal(m,expected) and torch.count_nonzero(out.masked_select(~m.expand_as(out))).item()==0)
    ts=t.clone();ts[:,0]=.125 # at Z=2, projected shift=.5 px
    out,m=warp(ts=ts,ss=ss)
    check('bilinear_support_rejects_partial_invalid',not m[:,0,0,3,4:6].any().item() and m[:,0,0,3,3].all().item())
    features=source.clone().requires_grad_(); dep=d.clone().requires_grad_()
    ts=t.clone();ts[:,0]=.35
    out,m=warp(ts=ts,src=features,depth=dep)
    loss=out[:,0,:,2:5,2:7].mean(); loss.backward()
    check('finite_nonzero_feature_and_depth_gradients',all(g is not None and torch.isfinite(g).all().item() and g.abs().sum().item()>0 for g in (features.grad,dep.grad)))
    return results


class PlaneSweepTests(unittest.TestCase):
    def test_cpu(self):
        self.assertEqual(len(run_tests('cpu')),8)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda(self):
        self.assertEqual(len(run_tests('cuda')),8)

    def test_resize_intrinsics(self):
        K = torch.tensor([[800.,0.,127.5],[0.,600.,95.5],[0.,0.,1.]],dtype=torch.float64)
        new = resize_intrinsics(K,(192,256),(48,64))
        expected = torch.tensor([[200.,0.,31.5],[0.,150.,23.5],[0.,0.,1.]],dtype=K.dtype)
        torch.testing.assert_close(new,expected)
        X = torch.tensor([.2,-.1,2.],dtype=K.dtype)
        uv = (K@X)[:2]/X[2]
        uv2 = (new@X)[:2]/X[2]
        torch.testing.assert_close(uv2,(uv+.5)/4-.5)

    def test_invalid_support_zero_gradient(self):
        src = torch.randn(1,2,4,5,requires_grad=True)
        I = torch.eye(3)[None]
        t = torch.zeros(1,3)
        d = torch.tensor([[1.,2.]])
        mask = torch.zeros(1,1,4,5,dtype=torch.bool)
        warped, valid = plane_sweep_warp(src,I,I,t,I,I,t,d,source_support=mask)
        self.assertFalse(valid.any().item())
        self.assertEqual(warped.abs().sum().item(),0)
        warped.sum().backward()
        self.assertEqual(src.grad.abs().sum().item(),0)

if __name__ == '__main__':
    unittest.main()
