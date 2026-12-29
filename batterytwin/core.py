from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

@dataclass(frozen=True)
class Params:
    Q: float=3.0
    r0: float=.025
    r1: float=.014
    tau1: float=18.
    r2: float=.022
    tau2: float=150.
    cap: float=80.
    rth: float=5.
    activation: float=1700.
    def vector(self):
        return np.array(list(vars(self).values()))
    @classmethod
    def from_vector(cls, values):
        return cls(*values)

def ocv(s):
    return 3.15 + .9*s + .12*np.tanh(8*(s-.45))

def resistance_factor(temperature, soc, activation):
    return np.exp(activation*(1/(temperature+273.15)-1/298.15))*(1+.3*(1-soc)**2)

def simulate(current, ambient, initial_soc, initial_temp, p, dt=10):
    """Vectorized exponential update with locally frozen electrothermal coupling.

    Positive current discharges. Outputs are end-of-interval V, T, SOC.
    """
    current=np.asarray(current)
    if current.ndim!=2 or dt<=0 or np.any(p.vector()<=0):
        raise ValueError("positive parameters, dt and 2D current required")
    z=np.asarray(initial_soc,dtype=float).copy()
    T=np.asarray(initial_temp,dtype=float).copy()
    ambient=np.asarray(ambient)
    a,b=np.zeros_like(z),np.zeros_like(z)
    out=np.empty((*current.shape,3))
    e1,e2,eth=np.exp(-dt/p.tau1),np.exp(-dt/p.tau2),np.exp(-dt/(p.cap*p.rth))
    for t,I in enumerate(current.T):
        f=resistance_factor(T,z,p.activation)
        a=e1*a+(1-e1)*I*p.r1*f
        b=e2*b+(1-e2)*I*p.r2*f
        heat=I**2*p.r0*f+a**2/(p.r1*f)+b**2/(p.r2*f)
        T=ambient+eth*(T-ambient)+(1-eth)*heat*p.rth
        z=z-dt*I/(3600*p.Q)
        out[:,t,:]=np.column_stack((ocv(z)-I*p.r0*resistance_factor(T,z,p.activation)-a-b,T,z))
    return out

def fit(data, one_rc=False):
    base=Params(Q=3.2,r0=.035,r1=.02,tau1=22,r2=.015,tau2=100,cap=100,rth=4,activation=1200).vector()
    lower=np.array([2.,.008,.003,4,.003,55,35,1,300])
    upper=np.array([4.,.065,.050,60,.060,500,180,12,3500])
    active=np.arange(9) if not one_rc else np.array([0,1,2,3,6,7,8])
    if one_rc: base[4]=1e-8
    def unpack(log):
        v=base.copy(); v[active]=np.exp(log); return Params.from_vector(v)
    def residual(log):
        pred=predict(data,unpack(log))
        return ((pred[:,:,:2]-data.observed)/np.array([.008,.20])).ravel()
    result=least_squares(residual,np.log(base[active]),bounds=(np.log(lower[active]),np.log(upper[active])),max_nfev=65)
    return unpack(result.x),dict(nfev=int(result.nfev), success=bool(result.success),cost=float(result.cost))

def predict(data,p):
    return simulate(data.current,data.ambient,data.initial_soc,data.initial_temp,p,data.dt)
