"""Halve the affinity step at extrema of six diagnostics in the initial grid."""
from concurrent.futures import ProcessPoolExecutor
from .kinetic_grid import derivative
from .kinetic_response import read
from ..provenance import save_csv

def key(r):
    return r["model"], float(r["n_n0"]), float(r["T"])

if __name__ == "__main__":
    peaks = read("eos_kinetic_peaks.csv")
    shifts = {key(r):r for r in read("eos_rev5_shift_npemu.csv")}
    extreme = {key(func(peaks, key=lambda r:float(r[field]))) for func,field in
               [(min,"pole_gap2"),(min,"residue_test"),(min,"Q_direct"),
                (max,"sector_K"),(max,"peak_over_half"),(max,"change")]}
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(derivative,[shifts[k] for k in sorted(extreme)],[0.025]*len(extreme)))
    save_csv("eos_kinetic_refine.csv", rows, __file__, dict(eps=.025, source="eos_kinetic_peaks.csv"))
