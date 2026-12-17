"""Independent numerical checks. Run with the locked dependencies. No via1 imports."""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.special import i0, i1
from scipy.integrate import quad

def joint():
    errors=[]
    for c in (1,1.2,2**.5,1.6,2,2.1,2.8,3,3.1,5.05,10,20):
        h=np.arccosh(c)
        grid=np.arange(-2500,2501)*.003
        kernel=1/np.cosh(grid[None,:]+np.arange(-1,2)[:,None]*h)
        result=linprog(np.r_[np.zeros(grid.size),-1],A_ub=np.c_[-kernel,np.ones(3)],
            b_ub=np.zeros(3),A_eq=np.r_[np.ones(grid.size),0][None,:],b_eq=[1],
            bounds=(0,None),method='highs')
        assert result.success
        exact=(1/c if c<=2**.5 else c/(2*np.sqrt(c*c-1)) if c<=2
               else 1/np.sqrt(c+1) if c<=3 else (c+1)/(3*c-1))
        errors.append(abs(exact+result.fun))
    print('12 three-frequency LPs, max absolute grid discrepancy',max(errors))
    assert max(errors)<3e-6

def exponential():
    def avg(f):
        return quad(lambda t:f(np.sin(t)),0,2*np.pi,epsabs=1.e-12,epsrel=1.e-12)[0]/(2*np.pi)
    def direct(x):
        m=avg(lambda s:s*np.exp(x*s))/avg(lambda s:np.exp(x*s))
        return 4*avg(lambda s:(1-s*s)*np.exp(-x*s))*avg(lambda s:(s-m)**2*np.exp(x*s))
    errs=[]
    for x in [.1,.48,1.,1.44,2.,3.]:
        q=i1(x)/i0(x)
        v=4*i0(x)**2/x*(1-2*q/x-q*q)**2
        h=.0002
        numerical=(direct(x-2*h)-8*direct(x-h)+8*direct(x+h)-direct(x+2*h))/(12*h)
        errs.append(abs(v-numerical))
    print('Direct quadrature K2(1.44)',np.sqrt(direct(1.44)),'max derivative discrepancy',max(errs))
    assert max(errs)<1.e-8

def kinetic():
    rng=np.random.default_rng(9912)
    ratios=[]
    for n in (2,3,7,11):
        for _ in range(25):
            a=rng.normal(size=(n,n))
            G=np.diag(np.exp(rng.uniform(-3,3,n)))
            H=np.diag(np.exp(rng.uniform(-2,2,n)))
            J=a-a.T
            L=H@(np.eye(n)+J)@H
            p=rng.normal(size=n)
            cap=(p@np.linalg.solve(G,p))*np.hypot(1,np.linalg.norm(J,2))/2
            for w in np.geomspace(.0001,1.e4,30):
                y=np.linalg.solve(L@G+1j*w*np.eye(n), L@p)
                ratios.append(-np.imag(p@y)/cap)
    print('Direct kinetic solves',len(ratios),'range in units of bound',min(ratios),max(ratios))
    assert min(ratios)>=0 and max(ratios)<=1+1.e-11

def radial():
    # Scalar characteristic equation for one Debye channel, relaxed frequency 1.
    # (1+tau*p)(1+p*p)+delta*tau*p = 0 for p=i*omega.
    def required(logtau,delta):
        tau=np.exp(logtau)
        p=max(np.roots([tau,1,tau*(1+delta),1]),key=lambda z:z.imag)
        assert p.imag>0 and p.real<0
        s=-p.real/abs(p)
        return 4*s*(1+s)
    err=[]
    for delta in [.001,.1,.3,1,3,5,7,7.9]:
        optimum=minimize_scalar(lambda t:-required(t,delta),bounds=(-5,4),method='bounded',
                                  options={'xatol':1.e-11})
        err.append(abs(optimum.fun+delta))
    print('8 scalar mode optimisations, max saturation error',max(err))
    assert max(err)<1.e-8

def thermal():
    with (Path(__file__).resolve().parents[1]/'results/eos_closures.csv').open() as f:
        rows=list(csv.DictReader(x for x in f if not x.startswith('#')))
    errs=[]
    for r in rows:
        t,b=float(r['trace']),float(r['slope'])
        def loss(u):
            z=1j*np.exp(u)
            return -2*np.imag((1+b*z)/(1+t*z+z*z))
        u=np.linspace(-18,18,3601)
        mid=u[loss(u).argmax()]
        peak=-minimize_scalar(lambda x:-loss(x),bounds=(mid-.02,mid+.02),method='bounded').fun
        errs.append(abs(peak-float(r['ratio'])))
    print('Thermal peaks',len(rows),'max absolute discrepancy',max(errs))
    assert len(rows)==324 and max(errs)<1.e-8

if __name__=='__main__':
    joint()
    exponential()
    kinetic()
    radial()
    thermal()
