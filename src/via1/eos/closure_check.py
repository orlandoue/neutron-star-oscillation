"""Thermal closure sensitivity at fixed background and rate Jacobian."""
import json
import numpy as np
from scipy.optimize import minimize_scalar
from .kinetic_response import read, N0, RESULTS, peaks, H, _key, jacobian_semi, get_matter
from ..provenance import save_csv

def evaluate(J, n, K):
    MU, a, b, G = n*J[0,0], -J[0,2:], n*J[2:,0], -J[2:,2:]
    jump = a @ np.linalg.solve(G,b)
    scale = np.sqrt(np.linalg.det(K @ G))
    trace = np.trace(K @ G)/scale
    slope = a @ K @ b/(scale*jump)
    peak,loss = peaks(MU,a,b,G,K)
    def direct(x):
        return -(MU-a @ np.linalg.solve(G + 1j*np.exp(x)*scale*np.linalg.inv(K),b)).imag
    x = np.linspace(-12,12,101)
    i = np.argmin([direct(t) for t in x])
    assert 0<i<len(x)-1
    opt = minimize_scalar(direct, bounds=(x[i-1],x[i+1]), method="bounded", options={"xatol":1e-11})
    np.testing.assert_allclose(-opt.fun,peak,rtol=1e-8)
    d = (trace+np.sqrt(trace**2-4))/2
    w = (slope-1/d)/(d-1/d)
    return dict(MU=MU,jump=jump,trace=trace,slope=slope,weight=w,other=1-w,
                residue_test=slope*(trace-slope)-1,ratio=2*peak/jump,
                matrix_ratio=-2*opt.fun/jump,scaled_freq=np.exp(opt.x),Q=1/loss)

def run():
    P = {p["key"]:p for p in map(json.loads,(RESULTS/"eos_rev5_shift_npemu_points.jsonl").read_text().splitlines())}
    data=read("eos_rev5_shift_npemu.csv")
    keys=lambda r:(r["model"],float(r["n_n0"]),float(r["T"]))
    rates={keys(r):r for r in read("eos_kinetic_grid.csv")}
    rows=[]
    for model in sorted({r["model"] for r in data}):
        group=[r for r in data if r["model"]==model]
        nn=N0*np.array([float(r["n_n0"]) for r in group])
        TT=np.array([float(r["T"]) for r in group])
        Y=np.array([[float(r["Ye_shift"]),float(r["Ymu_shift"])] for r in group])
        for J,n,T,r in zip(jacobian_semi(get_matter(model),nn,TT,Y),nn,TT,group):
            k=rates[keys(r)]
            K=np.array([float(k[f]) for f in ("K_ee","K_emu","K_mue","K_mumu")]).reshape(2,2)
            for i,name in enumerate(("muD_e","muD_mu"),2):
                def val(d,h):
                    return P[_key(model,n*(1+d),T*(1+h))][name]
                J[i,0]-=(val(H,0)-val(-H,0))/(2*H*n)
                J[i,1]-=(val(0,H)-val(0,-H))/(2*H*T)
            c=J[1].copy()
            c[2:]-=np.array([float(r["muD_e"]),float(r["muD_mu"])])/T
            for label,v in [('isentropic',J[1]),('isothermal',np.array([0.,1.,0.,0.])),('zero_source',c)]:
                D=J-np.outer(J[:,1],v)/v[1]
                rows.append(dict(model=model,n_n0=n/N0,T=T,closure=label,**evaluate(D,n,K)))
    save_csv('eos_closures.csv',rows,__file__,dict(h=H,eps=.05))
    for l in ('isentropic','isothermal','zero_source'):
        rr=[r for r in rows if r['closure']==l]
        print(l,len([r for r in rr if r['residue_test']<0]),max(rr,key=lambda r:r['ratio']))
if __name__=='__main__':
    run()
