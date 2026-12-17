"""Independent balance solves for the anomalous state, with a finer n,T stencil."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .closure_check import evaluate, read, jacobian_semi, get_matter, save_csv
from .urca import mu_delta_npemu
from .kinetic_grid import derivative

def solve(args):
    n,T,d0=args
    d,info=mu_delta_npemu(get_matter("SLy4","npemu"),n,T,guess=d0,return_info=True,xtol=1e-6)
    err=max(abs(np.log((info[f"dU_ec_{s}"]+info[f"mU_ec_{s}"])/(info[f"dU_nd_{s}"]+info[f"mU_nd_{s}"]))) for s in ("e","mu"))
    print(n,T,d,err,flush=True)
    return dict(n=n,T=T,muD_e=d[0],muD_mu=d[1],log_resid=err)

def run():
    n,T,h=.48,10.,.02
    r=next(a for a in read("eos_rev5_shift_npemu.csv") if a["model"]=="SLy4" and float(a["n_n0"])==3 and float(a["T"])==T)
    d0=np.array([float(r["muD_e"]),float(r["muD_mu"])])
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(solve,[(n*(1+i*h),T*(1+j*h),d0) for i,j in ((1,0),(-1,0),(0,1),(0,-1))]))
    save_csv("eos_stencil_points.csv",rows,__file__,dict(h=h,model="SLy4"))
    k=derivative(r,.025)
    K=np.array([float(k[f]) for f in ("K_ee","K_emu","K_mue","K_mumu")]).reshape(2,2)
    Y=[float(r["Ye_shift"]),float(r["Ymu_shift"])]
    J=jacobian_semi(get_matter("SLy4"),n,T,Y,rel=.001)[0]
    for i,name in enumerate(("muD_e","muD_mu"),2):
        J[i,0]-=(rows[0][name]-rows[1][name])/(2*h*n)
        J[i,1]-=(rows[2][name]-rows[3][name])/(2*h*T)
    c=J[1].copy()
    c[2:]-=d0/T
    result=evaluate(J-np.outer(J[:,1],c)/c[1],n,K)
    print(result)
    save_csv("eos_stencil_check.csv",[result],__file__,dict(h=h,eps=.025,rel=.001,model="SLy4",n=n,T=T))

if __name__=="__main__":
    run()
