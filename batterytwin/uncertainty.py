import numpy as np

def calibrate(pred,obs,alpha=.1,scale=(.008,.20)):
    """Split-conformal max error over both channels and all times per trajectory."""
    if not 0<alpha<1: raise ValueError("alpha must be in (0,1)")
    score=np.max(np.abs(pred-obs)/np.asarray(scale),axis=(1,2))
    rank=int(np.ceil((len(score)+1)*(1-alpha)))
    q=float(np.sort(score)[rank-1]) if rank<=len(score) else float("inf")
    return np.asarray(scale)*q

def coverage(pred,obs,halfwidth):
    inside=np.abs(pred-obs)<=halfwidth
    return dict(trajectory=float(np.mean(np.all(inside,axis=(1,2)))),point=np.mean(inside,axis=(0,1)).tolist(), halfwidth=halfwidth.tolist())
