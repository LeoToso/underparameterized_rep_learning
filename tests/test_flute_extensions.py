import unittest
import numpy as np
import torch

from fedrepr.core import Client
from fedrepr.comparison_methods import (
    split_moment_matrix,top_basis,flute_linear_step,nc_penalty,
    GeneralFlute,AlternatingControl,evaluate_model,
)


class FluteGradientTests(unittest.TestCase):
    def test_algorithm1_matches_autograd_of_paper_loss_and_regularizer(self):
        torch.manual_seed(4)
        m,d,k,c=3,5,2,2
        a=torch.randn(m,d,d,dtype=torch.float64)
        g=a.transpose(-1,-2)@a+torch.eye(d,dtype=torch.float64)
        z=torch.randn(m,d,c,dtype=torch.float64)
        b=torch.randn(d,k,dtype=torch.float64,requires_grad=True)
        w=torch.randn(m,k,c,dtype=torch.float64,requires_grad=True)
        prediction=b[None]@w
        data=(prediction*(g@prediction)).sum()-2*(prediction*z).sum()
        flat=w.permute(1,0,2).reshape(k,-1)
        regularizer=-.25*(b@flat).square().sum()+.125*(
            (b.T@b).square().sum()+(flat@flat.T).square().sum())
        db,dw=torch.autograd.grad(data,(b,w),retain_graph=True)
        rb,rw=torch.autograd.grad(regularizer,(b,w))
        nb,nw=flute_linear_step(b.detach(),w.detach(),g.numpy(),z.numpy(),.002,.003)
        torch.testing.assert_close(nb,b-.002*db-.003*rb,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(nw,w-.002*dw-.003*rw,atol=1e-12,rtol=1e-12)

    def test_split_initializer_discards_odd_observation_and_uses_two_messages(self):
        rng=np.random.default_rng(8)
        x=rng.normal(size=(3,7,5)); y=rng.normal(size=(3,7))
        matrix,a,b=split_moment_matrix(x,y)
        xx=x.copy(); yy=y.copy()
        xx[:,-1]=1e10; yy[:,-1]=1e10
        np.testing.assert_array_equal(matrix,split_moment_matrix(xx,yy)[0])
        self.assertEqual(a.size+b.size,2*3*5)
        np.testing.assert_allclose(matrix,matrix.T)

    def test_population_messages_recover_example1_top_direction(self):
        d,m=6,3
        theta=np.eye(d,m)*np.array([3.,2.,1.])
        x=np.tile(np.sqrt(d)*np.eye(d)[None],(m,2,1))
        y=np.einsum("mnd,dm->mn",x,theta)
        matrix,_,_=split_moment_matrix(x,y)
        np.testing.assert_allclose(matrix,theta@theta.T/m,atol=1e-14)
        basis=top_basis(matrix,1)
        self.assertAlmostEqual(abs(float(basis[0,0])),1.)
        averaged=np.eye(d,m).mean(1)
        self.assertAlmostEqual(averaged[0]**2/np.dot(averaged,averaged),1/m)

    def test_nc_mask_and_server_step(self):
        rng=np.random.default_rng(9)
        def client():
            def split(n):
                x=rng.normal(size=(n,4))
                labels=np.eye(3)[rng.integers(0,2,n)]
                return x,labels
            return Client(*split(10),*split(5),*split(5))
        clients=[client(),client()]
        model=GeneralFlute(clients,2,0,torch.device("cpu"),0.,
                           server_lr=.01,nc_weight=0,head_penalty=0,feature_penalty=0)
        old=model.h.clone().requires_grad_(True)
        expected=old-.01*torch.autograd.grad(nc_penalty(old,model.present).sum(),old)[0]
        basis=model.b.clone()
        model.step()
        torch.testing.assert_close(model.h,expected.detach())
        torch.testing.assert_close(model.b,basis)

    def test_nonlinear_control_matches_parameter_budget_and_has_strict_bottleneck(self):
        rng=np.random.default_rng(3)
        def split(n):
            return rng.normal(size=(n,4)),np.eye(3)[rng.integers(0,3,n)]
        clients=[Client(*split(12),*split(5),*split(5)) for _ in range(2)]
        device=torch.device("cpu")
        linear=AlternatingControl(clients,2,1,device,.001,"deep-linear-mse",hidden=8)
        nonlinear=AlternatingControl(clients,2,1,device,.001,"nonlinear-mse",hidden=8)
        for a,b in zip(linear.rep.parameters(),nonlinear.rep.parameters()):
            torch.testing.assert_close(a,b)
        self.assertEqual(sum(p.numel() for p in linear.rep.parameters()),
                         sum(p.numel() for p in nonlinear.rep.parameters()))
        self.assertEqual(nonlinear.rep(torch.zeros(7,4)).shape,(7,2))
        nonlinear.step()
        score=evaluate_model(nonlinear,clients,"val")
        self.assertTrue(np.isfinite(score["mse"]))
        self.assertEqual(linear.payload,nonlinear.payload)


if __name__=="__main__":
    unittest.main()
