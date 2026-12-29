"""Reproducible simulated experiments; no real battery measurements."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Batch:
    ids: tuple
    current: np.ndarray
    ambient: np.ndarray
    initial_soc: np.ndarray
    initial_temp: np.ndarray
    observed: np.ndarray
    truth: np.ndarray
    dt: float=10.

def reference(I,ambient,z0,T0,params,dt=10,substeps=10):
    """Independent RK4 solution of continuous nonlinear two-RC model."""
    Q,r0,r1,tau1,r2,tau2,cap,rth,E=params.T
    x=np.column_stack((z0,np.zeros_like(z0),np.zeros_like(z0),T0))
    out=np.zeros((*I.shape,3))
    def rhs(x,j):
        z,u,v,T=x.T
        f=np.exp(E*(1/(T+273.15)-1/298.15))*(1+.3*(1-z)**2)
        h=j*j*r0*f+u*u/(r1*f)+v*v/(r2*f)
        return np.column_stack((-j/(3600*Q),(j*r1*f-u)/tau1,(j*r2*f-v)/tau2,(h-(T-ambient)/rth)/cap))
    h=dt/substeps
    for t,j in enumerate(I.T):
        for _ in range(substeps):
            a=rhs(x,j); b=rhs(x+h*a/2,j); c=rhs(x+h*b/2,j); d=rhs(x+h*c,j)
            x=x+h*(a+2*b+2*c+d)/6
        z,u,v,T=x.T
        f=np.exp(E*(1/(T+273.15)-1/298.15))*(1+.3*(1-z)**2)
        V=3.15+.9*z+.12*np.tanh(8*(z-.45))-j*r0*f-u-v
        out[:,t,:]=np.column_stack((V,T,z))
    return out

def make_batch(name,n,seed,ood=False,steps=100):
    rng=np.random.default_rng(seed)
    ambient=rng.uniform(2,10,n) if ood else rng.uniform(19,33,n)
    z0=rng.uniform(.72,.90,n)
    T0=ambient+rng.uniform(0,2,n)
    I=np.empty((n,steps))
    for j in range(n):
        pulses=rng.uniform(-.8,5.2 if ood else 3.4, size=(steps+4)//5)
        I[j]=np.repeat(pulses,5)[:steps]+.20*np.sin(np.arange(steps)*.8+rng.uniform(0,6))
    nominal=np.array([3.,.025,.014,18.,.022,150.,80.,5.,1700.])
    params=nominal[None,:]*np.exp(rng.normal(0,.025 if not ood else .04,(n,9)))
    if ood:
        params[:,0]*=.92; params[:,1:3]*=1.18
    truth=reference(I,ambient,z0,T0,params)
    observed=truth[:,:,:2]+rng.normal(0,[.003,.08],truth[:,:,:2].shape)
    return Batch(tuple(f"{name}-{i:03d}" for i in range(n)),I,ambient,z0,T0,observed,truth)

def splits():
    return {k:make_batch(k,n,seed,ood) for k,n,seed,ood in [
        ("train",30,101,False),("validation",10,102,False),("calibration",80,103,False),
        ("id_test",80,104,False),("ood_test",80,105,True)]}
