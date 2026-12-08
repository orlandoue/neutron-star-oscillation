"""the m=2 compression estimate of App. D (bar_compression.py) redone with the
full-GR (Lindblom-Detweiler) l=2 f-mode eigenfunction instead of the relativistic-Cowling one.

Same stars (SLy4, SLy4_L106, DD2, FSU2, NL3 at 1.8 Msun and 0.97 M_max), same frozen modulus M_U, same
rotation-law grid, Delta M profiles and formulas (bar_compression.damping).  The only change is the shape
of the deformation:
  * Lagrangian compression  Delta n/n = -theta,  theta = r^l e^{-nu/2} X / M_U  (LD gauge; this is the
    exact comoving compression INCLUDING the metric perturbation, mode_bound_GR.tex);
  * coordinate displacement xi^r = r^{l-1} e^{-lam/2} W,  horizontal  Vc = -r^l V  (Cowling-code convention);
  * Eulerian density for the quadrupole, delta eps = -(eps+P) theta - eps' xi^r  (as in the Cowling run).
The QNM eigenfunction is complex (Im w / Re w ~ 1e-4); it is normalised to real W(0) and the real part is
used; max |Im|/|Re| of the compression is recorded.
Outputs: results/remnant_rev4_modes_bar_GR.csv, results/remnant_rev4_modes_bar_GR_summary.json
Usage: python -m via1.remnant.bar_fullgr
"""
from __future__ import annotations

import itertools
import sys

import numpy as np

from via1.modes.core import MSUN_KM
from via1.modes.fullgr import FullGRPolar, find_fmode
from via1.modes.core import freq_kHz
from via1.provenance import save_csv, save_json
from via1.remnant.bar_compression import (EOS, MASSES, LAWS, OMAX_KHZ, OP_OVER_OMAX, NSAT, star_for, fmode,
                                          omega_law, damping, dM_profiles)

STRESS = {"SLy4_L106"}


def fmode_gr(st):
    """GR analogue of bar_compression.fmode (frozen modulus), on the same even nodes."""
    p = FullGRPolar(st)
    w, res = find_fmode(p, "U")
    ef = p.eigenfunction(w, "U")
    bg = p.bg
    nd = ef["nodes"]
    th = ef["theta"]
    imfrac = float(np.max(np.abs(th.imag)) / np.max(np.abs(th.real)))
    th = th.real
    xr = ef["xi_r"].real
    V = ef["Vc"].real
    h, lam, nu, deps = bg.h[nd], bg.lam[nd], bg.nu[nd], bg.depsdr[nd]
    dn_eul = -th - deps / h * xr
    return dict(w=w.real, f_kHz=freq_kHz(w.real), tau_s=1 / (w.imag * 2.99792458e5), r=ef["r"], xr=xr, V=V,
                Dn_lag=-th, dn_eul=dn_eul, deps=h * dn_eul, h=h, lam=lam, nu=nu, MU=bg.MU[nd], MR=bg.MR[nd],
                P=bg.P[nd], res=res, im_frac=imfrac)


def compression_fraction(fm):
    """F_c with the fluid kinetic energy (frozen modulus): int e^{(l+n)/2} M_U theta^2 r^2 / (w^2 K_fl)."""
    r = fm["r"]
    wK = fm["h"] * np.exp((fm["lam"] - fm["nu"]) / 2) * r**2
    K = np.trapezoid(wK * (np.exp(fm["lam"]) * fm["xr"]**2 + 6 * fm["V"]**2 / r**2), r)
    E = np.trapezoid(np.exp((fm["lam"] + fm["nu"]) / 2) * fm["MU"] * fm["Dn_lag"]**2 * r**2, r)
    kap = np.sqrt(np.trapezoid(wK * fm["Dn_lag"]**2, r) / np.trapezoid(wK * fm["dn_eul"]**2, r))
    return E / (fm["w"]**2 * K), kap


def run(eos=EOS, masses=MASSES):
    rows, stars = [], []
    for model, Mt in itertools.product(eos, masses):
        t, st, Mmax = star_for(model, Mt)
        fc = fmode(st)
        fg = fmode_gr(st)
        Fc_c, kap_c = compression_fraction(fc)
        Fc_g, kap_g = compression_fraction(fg)
        s = dict(model=model, set="stress" if model in STRESS else "physical", M=st.M / MSUN_KM, R_km=st.R,
                 f_Cow_kHz=fc["f_kHz"], f_GR_kHz=fg["f_kHz"], tau_GR_s=fg["tau_s"], res_GR=fg["res"],
                 im_frac_theta_GR=fg["im_frac"], Fc_U_Cow=Fc_c, Fc_U_GR=Fc_g, kappa_Cow=kap_c, kappa_GR=kap_g)
        stars.append(s)
        print(s, flush=True)
        dMs_c, n_r = dM_profiles(t, fc)
        dMs_g, _ = dM_profiles(t, fg)
        core = (n_r >= NSAT).astype(float)
        for (law, q, rc, rmax), omk, opr in itertools.product(LAWS, OMAX_KHZ, OP_OVER_OMAX):
            Om = 2 * np.pi * omk * 1e3 / 2.99792458e5
            Op = opr * Om
            sig = lambda v: 2 * np.abs(Om * omega_law(v, q, rc, rmax) - Op)
            for dmk in dMs_c:
                for amp, w in (("Lagrangian", 1.0), ("Lagrangian,core", core)):
                    if dmk == "envelope" and amp != "Lagrangian":
                        continue
                    dc = damping(fc, sig, Op, dMs_c[dmk] * w, "lag")
                    dg = damping(fg, sig, Op, dMs_g[dmk] * w, "lag")
                    rows.append(dict(model=model, set=s["set"], M=s["M"], law=law, Omax_kHz=omk, Op_over_Omax=opr,
                                     f2_kHz=2 * opr * omk, dM_profile=dmk, amplitude=amp,
                                     LGW_over_Edot_Cow=dc["LGW_over_Edot"], LGW_over_Edot_GR=dg["LGW_over_Edot"],
                                     ratio_GR_over_Cow=dg["LGW_over_Edot"] / dc["LGW_over_Edot"],
                                     tau_in_ms_Cow=dc["tau_in_ms"], tau_in_ms_GR=dg["tau_in_ms"],
                                     tau_sig_ms_Cow=dc["tau_sig_ms"], tau_sig_ms_GR=dg["tau_sig_ms"],
                                     tauGW_in_ms_Cow=dc["tauGW_in_ms"], tauGW_in_ms_GR=dg["tauGW_in_ms"]))
    params = dict(eos=list(eos), masses=list(masses), laws=LAWS, Omax_kHz=OMAX_KHZ, Op_over_Omax=OP_OVER_OMAX,
                  modulus="U (frozen)", eigenfunction="Lindblom-Detweiler full GR vs relativistic Cowling")
    save_csv("remnant_rev4_modes_bar_GR.csv", rows, __file__, params)
    summ = dict(stars=stars)
    for amp in ("Lagrangian", "Lagrangian,core"):
        for dmk in ("cold", "hot", "envelope"):
            for st_ in ("physical", "stress"):
                rs = [r for r in rows if r["amplitude"] == amp and r["dM_profile"] == dmk and r["set"] == st_]
                if not rs:
                    continue
                key = f"{amp}|{dmk}|{st_}"
                g = np.array([r["LGW_over_Edot_GR"] for r in rs]); c = np.array([r["LGW_over_Edot_Cow"] for r in rs])
                rat = g / c
                summ[key] = dict(LGW_over_Edot_GR_min=float(g.min()), LGW_over_Edot_GR_median=float(np.median(g)),
                                 LGW_over_Edot_Cow_min=float(c.min()), LGW_over_Edot_Cow_median=float(np.median(c)),
                                 ratio_GR_over_Cow_min=float(rat.min()), ratio_GR_over_Cow_median=float(np.median(rat)),
                                 ratio_GR_over_Cow_max=float(rat.max()),
                                 tau_in_ms_GR_min=float(min(r["tau_in_ms_GR"] for r in rs)),
                                 tau_in_ms_Cow_min=float(min(r["tau_in_ms_Cow"] for r in rs)),
                                 tau_sig_ms_GR_min=float(min(r["tau_sig_ms_GR"] for r in rs)),
                                 tau_sig_ms_Cow_min=float(min(r["tau_sig_ms_Cow"] for r in rs)))
    save_json("remnant_rev4_modes_bar_GR_summary.json", summ, __file__, params)
    return rows, summ


if __name__ == "__main__":
    if "--quick" in sys.argv:
        run(eos=["SLy4"], masses=(1.8,))
    else:
        r, s = run()
        for k, v in s.items():
            if k != "stars":
                print(k, {a: round(b, 4) for a, b in v.items()})
