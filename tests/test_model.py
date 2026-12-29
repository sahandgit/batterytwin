import unittest
import numpy as np
from batterytwin.core import Params,simulate,predict,fit
from batterytwin.data import make_batch,reference,splits
from batterytwin.baseline import features,fit_ridge
from batterytwin.uncertainty import calibrate,coverage

class ModelTests(unittest.TestCase):
    def test_zero_current_equilibrium(self):
        result=simulate(np.zeros((2,30)),[25.,30.],[.8,.7],[25.,30.],Params())
        np.testing.assert_allclose(result[:,:,2],np.tile([[.8],[.7]],(1,30)))
        np.testing.assert_allclose(result[:,:,1],np.tile([[25.],[30.]],(1,30)))
    def test_soc_conservation(self):
        I=np.array([[1.,-1.,2.,0.]])
        y=simulate(I,[25.],[.8],[25.],Params(),dt=5)
        np.testing.assert_allclose(y[0,:,2],.8-5*np.cumsum(I[0])/10800)
    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            simulate(np.zeros((1,5)),[25],[.8],[25],Params(Q=-1))
    def test_refinement(self):
        p=Params(); I=np.ones((1,20))
        ref=reference(I,np.array([25.]),np.array([.8]),np.array([25.]),p.vector()[None,:],substeps=40)
        coarse=simulate(I,[25.],[.8],[25.],p)
        fine=simulate(np.repeat(I,4,axis=1),[25.],[.8],[25.],p,dt=2.5)[:,3::4,:]
        self.assertLess(np.linalg.norm(fine-ref),np.linalg.norm(coarse-ref))
    def test_reference_convergence(self):
        p=Params(); I=np.array([[1.,3.,0,2.]])
        args=(I,np.array([25.]),np.array([.8]),np.array([25.]),p.vector()[None,:])
        a=reference(*args,substeps=2); b=reference(*args,substeps=10); c=reference(*args,substeps=40)
        self.assertLess(np.linalg.norm(b-c),np.linalg.norm(a-c))
    def test_batch_reproducibility(self):
        a=make_batch("a",2,12,steps=20); b=make_batch("a",2,12,steps=20)
        np.testing.assert_array_equal(a.observed,b.observed)
    def test_split_ids(self):
        batches=splits()
        ids=[i for b in batches.values() for i in b.ids]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertLess(batches["ood_test"].ambient.max(),batches["train"].ambient.min())
    def test_fit_recovery(self):
        data=make_batch("train",12,101,steps=60)
        p,status=fit(data)
        self.assertTrue(status["success"])
        self.assertLess(abs(p.Q-3),.25)
        self.assertLess(abs(p.r0-.025),.007)
        self.assertLess(np.sqrt(np.mean((predict(data,p)[:,:,0]-data.truth[:,:,0])**2)),.015)
    def test_baseline_no_future_features(self):
        d=make_batch("x",2,10,steps=30); x=features(d); d.current[:,10:]+=3
        np.testing.assert_allclose(x[:,:10],features(d)[:,:10])
    def test_ridge_shapes(self):
        d=make_batch("x",3,10,steps=25)
        self.assertEqual(fit_ridge(d,1)(d).shape,(3,25,2))
    def test_conformal_rank(self):
        pred=np.zeros((9,3,2)); obs=pred.copy(); obs[:,1,0]=np.arange(9)
        hw=calibrate(pred,obs,alpha=.2,scale=(1,1))
        np.testing.assert_allclose(hw,[7,7])
        self.assertAlmostEqual(coverage(pred,obs,hw)["trajectory"],8/9)
    def test_conformal_small_sample(self):
        self.assertTrue(np.isinf(calibrate(np.zeros((2,1,2)),np.zeros((2,1,2)))).all())

if __name__=="__main__": unittest.main()
