"""Check the exceptional sign against the affinity step and EOS Jacobian step."""
import numpy as np
import json
from .closure_check import evaluate, read, jacobian_semi, H, RESULTS, get_matter, _key, save_csv
from .kinetic_grid import derivative

def run():
    model,n,T = "SLy4",.48,10.
    r=next(a for a in read("eos_rev5_shift_npemu.csv") if a["model"]==model and float(a["n_n0"])==3 and float(a["T"])==T)
    P={p["key"]:p for p in map(json.loads,(RESULTS/"eos_rev5_shift_npemu_points.jsonl").read_text().splitlines())}
    rows=[]
    for eps in (.05,.025):
        k=derivative(r,eps)
        K=np.array([float(k[f]) for f in ("K_ee","K_emu","K_mue","K_mumu")]).reshape(2,2)
        for rel in (.002,.001):
            Y=[float(r["Ye_shift"]),float(r["Ymu_shift"])]
            J=jacobian_semi(get_matter(model),n,T,Y,rel=rel)[0]
            for i,name in enumerate(("muD_e","muD_mu"),2):
                def val(d,h):
                    return P[_key(model,n*(1+d),T*(1+h))][name]
                J[i,0]-=(val(H,0)-val(-H,0))/(2*H*n)
                J[i,1]-=(val(0,H)-val(0,-H))/(2*H*T)
            for f in np.linspace(0,1,21):
                c=J[1].copy()
                c[2:]-=f*np.array([float(r["muD_e"]),float(r["muD_mu"])])/T
                D=J-np.outer(J[:,1],c)/c[1]
                rows.append(dict(eps=eps,rel=rel,f=f,**evaluate(D,n,K)))
    save_csv("eos_closure_refine.csv",rows,__file__,dict(model=model,n=n,T=T,h=H))
if __name__=="__main__":
    run()
