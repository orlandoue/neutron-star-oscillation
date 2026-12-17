"""numbers for the mode-filtering bound (Proposition `filter` in thmB.tex).

eta = dM_eff/(3K - 4 dM_eff) for a mode driven in its resonance band, with dM_eff/K <= max_i dM_i/M_U,i,
and H <= sqrt(1 - 3 eta^2/4)/(1 - eta^2).
Run: PYTHONPATH=src .venv/Scripts/python -m via1.bounds.run_rev3_filter
Output: results/bounds_rev3_filter.json
"""
import numpy as np

from via1.provenance import save_json


def H_bound(eta):
    return np.sqrt(1 - 0.75 * eta ** 2) / (1 - eta ** 2)


def main():
    out = {}
    for name, dM_over_MR in [("cold_transparent_max", 0.1843), ("trapped_max", 0.067), ("heat_exchange_trapped", 0.77),
                             ("unity", 1.0)]:
        r = dM_over_MR / (1 + dM_over_MR)            # dM/M_U
        eta = r / (3 - 4 * r)
        out[name] = {"dM_over_MR": dM_over_MR, "dM_over_MU": r, "eta_resonant_band": eta,
                     "H_bound": float(H_bound(eta)) if eta < 1 else None,
                     "H_minus_1_bound": float(H_bound(eta) - 1) if eta < 1 else None}
    save_json("bounds_rev3_filter.json", out, __file__, {"formula": "eta = r/(3-4r), r = dM/M_U"})
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
