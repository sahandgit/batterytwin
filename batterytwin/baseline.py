"""Regularized feature-bank virtual sensor; no future output measurements."""
import numpy as np

def features(d):
    I=d.current
    amb=np.broadcast_to(d.ambient[:,None],I.shape)
    T0=np.broadcast_to(d.initial_temp[:,None],I.shape)
    z0=np.broadcast_to(d.initial_soc[:,None],I.shape)
    z=z0-np.cumsum(I,axis=1)*d.dt/(3*3600)
    cols=[I,I**2,z,z**2,np.tanh(8*(z-.45)),amb,T0, I*(amb-25),I**2*(amb-25)]
    for tau in (6,18,50,150,450):
        for inp in (I,I**2):
            y=np.zeros_like(I); a=np.exp(-d.dt/tau)
            for t in range(I.shape[1]):
                y[:,t]=a*(y[:,t-1] if t else 0)+(1-a)*inp[:,t]
            cols.extend([y,y*(amb-25)])
    return np.stack(cols,axis=-1)

def fit_ridge(d,alpha):
    X=features(d).reshape(-1,features(d).shape[-1]); Y=d.observed.reshape(-1,2)
    mu=X.mean(0); sd=X.std(0)+1e-12; Z=(X-mu)/sd
    ym=Y.mean(0); b=np.linalg.solve(Z.T@Z+alpha*np.eye(Z.shape[1]),Z.T@(Y-ym))
    return lambda x: ((features(x)-mu)/sd)@b+ym
