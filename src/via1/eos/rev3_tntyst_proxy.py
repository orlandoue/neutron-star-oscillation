"""TNTYST-like microphysics proxy and SLy4_L76 symmetry-energy sign check.

TNTYST (Togashi et al., NPA 961, 78 (2017), arXiv:1702.05324, INSPIRE 1514011): n0 = 0.16 fm^-3,
E0 = -16.09 MeV, K = 245 MeV, J (E_sym) = 30.0 MeV (Sec. 2 of the paper), L = 35 MeV (Sec. 4 of the paper),
M_max = 2.21 Msun (Sec. 2); R_1.4 = 11.54 km and R_Mmax = 10.19 km from the CompOSE entry page
(https://compose.obspm.fr/eos/105). CompOSE lists K_sym = 0.0 (placeholder: not given in the paper).

(1) cold beta-equilibrated npe-mu (and npe) Delta M, M_R, Delta M/M_R, local Q_min at n = 0.30 fm^-3
    (= 2 n_sat with the Chabanov & Rezzolla convention n_sat = 0.15) for the members with L closest to 35 MeV,
    compared with the Delta M implied by Chabanov & Rezzolla (PRL 134, 071402) low/medium/high.
(2) Harris (2025, arXiv:2505.12133) Eq. (22) at n0 for (J, L) = (30, 35) and the exact Delta M of the
    parabolic functional (J=30, L=35, K=245, Ksym=0) at n0 and at 0.30 fm^-3 (extrapolation; Ksym unknown,
    so scanned over -100..+100 MeV).
(3) S(n) of SLy4_L76 (dL = 30) and SLy4_L106 (dL = 60): sign over 1e-4 .. 1.5 fm^-3.

    PYTHONPATH=src .venv/Scripts/python -m via1.eos.rev3_tntyst_proxy
"""
from __future__ import annotations
import numpy as np
from .constants import zeta_max_cgs, dM_from_zeta_cgs
from .harris import Parabolic, dM_n0_harris
from .matter import Matter
from .skyrme import Skyrme
from .tables import get_matter
from ..provenance import save_csv, save_json

N_CR = 0.30
CR = {"low": 0.4e30, "medium": 1.0e30, "high": 2.4e30}   # zeta_hat [g cm^-1 s^-1] at 1 kHz (as in analysis_phase3)
MEMBERS = ["NL3wr_0.06", "FSU2wr_0.06", "SLy4", "IUFSU", "FSU2wr_0.04", "DD2", "NL3wr_0.03"]


def qmin(MR, dM):
    return 2 * np.sqrt(MR * (MR + dM)) / dM


def proxy():
    rows = []
    for m in MEMBERS:
        for reg in ("npemu", "npe"):
            o = get_matter(m, reg).moduli(N_CR, 0.0)
            r = dict(model=m, regime=reg, n=N_CR, Yp=float(o["Yp"]), M_R=o["M_R"], M_U=o["M_U"], dM=o["dM"],
                     dM_over_MR=o["dM"] / o["M_R"], Qmin_local=o["Qmin"],
                     zeta_max_1kHz=float(zeta_max_cgs(o["dM"])))
            for k, z in CR.items():
                d = float(dM_from_zeta_cgs(z))
                r[f"CR_{k}_dM"] = d
                r[f"CR_{k}_over_micro"] = d / o["dM"]
                r[f"CR_{k}_dM_over_MR"] = d / o["M_R"]
                r[f"CR_{k}_Q"] = qmin(o["M_R"], d)
            rows.append(r)
            print(f"{m:12s} {reg:6s} Yp={r['Yp']:.4f} MR={o['M_R']:.2f} dM={o['dM']:.4f} "
                  f"dM/MR={r['dM_over_MR']:.4f} Q={o['Qmin']:.1f}  CR/micro: "
                  + " ".join(f"{r[f'CR_{k}_over_micro']:.1f}" for k in CR))
    save_csv("eos_rev3_tntyst_proxy.csv", rows, __file__, dict(n=N_CR, members=MEMBERS, zeta_hat=CR))
    return rows


def harris_tntyst():
    J, L, K, n0 = 30.0, 35.0, 245.0, 0.16
    dMh, x = dM_n0_harris(J, L, n0)
    out = dict(J=J, L=L, K=K, n0=n0, x_harris=x, dM_harris_n0=dMh, zeta_max_1kHz_n0=float(zeta_max_cgs(dMh)),
               parabolic=[])
    for Ks in (-100.0, 0.0, 100.0):
        mm = Matter(Parabolic(n0=n0, Bsat=16.09, K=K, J=J, L=L, Ksym=Ks, name=f"TNTYST-parab(Ksym={Ks})"), "npe")
        for n in (n0, N_CR):
            o = mm.moduli(n, 0.0)
            out["parabolic"].append(dict(Ksym=Ks, n=n, Yp=float(o["Yp"]), M_R=o["M_R"], dM=o["dM"],
                                         dM_over_MR=o["dM"] / o["M_R"], Qmin=o["Qmin"]))
    for k, z in CR.items():
        out[f"CR_{k}_dM"] = float(dM_from_zeta_cgs(z))
    print("Harris Eq.22 TNTYST:", dMh, "x =", x)
    for p in out["parabolic"]:
        print("  parab", p)
    save_json("eos_rev3_tntyst_harris.json", out, __file__)
    return out


def sym_energy_sign():
    n = np.geomspace(1e-4, 1.5, 4000)
    res = {}
    for nm, dL in (("SLy4", 0.0), ("SLy4_L76", 30.0), ("SLy4_L106", 60.0)):
        sk = Skyrme(dL=dL, name=nm)
        S_diff = sk.energy_per_baryon_T0(n, 0.0) - sk.energy_per_baryon_T0(n, 0.5)   # E_PNM - E_SNM
        h = 1e-3                                                                        # curvature def. (delta)
        Ed = lambda d: sk.energy_per_baryon_T0(n, (1 - d) / 2)
        S2 = (Ed(h) - 2 * Ed(0.0) + Ed(-h)) / (2 * h * h)
        neg = lambda S: (float(n[S < 0].min()), float(n[S < 0].max())) if np.any(S < 0) else None
        res[nm] = dict(dL=dL, S_diff_min=float(S_diff.min()), n_at_S_diff_min=float(n[np.argmin(S_diff)]),
                       S2_min=float(S2.min()), n_at_S2_min=float(n[np.argmin(S2)]),
                       S_diff_negative_range=neg(S_diff), S2_negative_range=neg(S2),
                       S2_at=dict((f"{x:g}", float(np.interp(x, n, S2))) for x in (0.001, 0.01, 0.03, 0.05, 0.08, 0.16)))
        print(nm, res[nm])
    save_json("eos_rev3_sly4_S_sign.json", res, __file__, dict(n_range=[1e-4, 1.5], npts=4000))
    return res


def main():
    proxy()
    harris_tntyst()
    sym_energy_sign()


if __name__ == "__main__":
    main()
