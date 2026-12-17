"""Reconstruct K from stored balance points using a central affinity step.
Run after rev5_shift. No new balance solve or external tables are required.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .rev4_onsager import R_of, N0
from .kinetic_response import read, sector
from .tables import get_matter
from ..provenance import save_csv

def derivative(row, eps=0.05):
    model = row["model"]
    n, T = float(row["n_n0"])*N0, float(row["T"])
    matter = get_matter(model, "npemu")
    d = np.array([float(row[k]) for k in ("muD_e","muD_mu")])
    Y = np.array([float(row[k]) for k in ("Ye_shift","Ymu_shift")])
    def net(e):
        return R_of(matter,n,T,d+e,Y)[0]
    K = np.column_stack([(net(e)-net(-e))/(2*eps*T) for e in eps*T*np.eye(2)])
    return dict(model=model, n_n0=n/N0, T=T, eps=eps, K_ee=K[0,0], K_emu=K[0,1],
                K_mue=K[1,0], K_mumu=K[1,1], eta=sector(K))

if __name__ == "__main__":
    data = read("eos_rev5_shift_npemu.csv")
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = []
        for row in pool.map(derivative, data):
            print(row, flush=True)
            rows.append(row)
    save_csv("eos_kinetic_grid.csv", rows, __file__, dict(input="eos_rev5_shift_npemu.csv",eps=.05))
