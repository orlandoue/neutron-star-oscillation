"""Finite damping necessary condition from the positive Debye disk and relaxed Rayleigh quotient."""
import math
import csv
from ..provenance import RESULTS, save_csv

def budget(q, gravity):
    # q = max delta/(2 sqrt(1+delta)), delta = Delta M / M_R.
    return 2*q*(math.hypot(1,q)+q)*(1+gravity)

def needed(Qinv):
    s=Qinv/math.hypot(2,Qinv)
    return 4*s*(1+s)

def run():
    out=[]
    for path in [RESULTS/'modes_audit_dissipative_realistic.csv',*sorted(RESULTS.glob('modes_dissipative_test_radial_f*.csv'))]:
        with path.open() as f:
            rows=list(csv.DictReader(l for l in f if not l.startswith('#')))
        # The relaxed fundamental, also for the first overtone.
        fundamental={(r["model"],r["target"]):float(r["Gstar_over_wR2"]) for r in rows if r["mode"]=="F"}
        for r in rows:
            q=float(r["q_max"])
            g=fundamental[(r["model"],r["target"])] if fundamental else float(r["B_rig"])/q-1
            b=budget(q,g)
            y=needed(float(r["Qinv"]))
            out.append(dict(file=path.name,model=r.get("model","polytrope"),target=r.get("target",r.get("f")),
                            mode=r["mode"],channels=r.get("channels","1ch"),omega_tau=r["omega_tau"],
                            required=y,available=b,fraction=y/b))
    save_csv("modes_variational.csv",out,__file__,dict(denominator="relaxed fundamental for every mode"))
    for flag in [True,False]:
        a=[r for r in out if (r["model"]=="polytrope")==flag]
        print(len(a),max(a,key=lambda r:r['fraction']))
if __name__=="__main__":
    run()
