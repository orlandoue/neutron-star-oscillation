"""compression of an m=2 density pattern crossing a differentially rotating
remnant, and a rate-independent ceiling on its bulk-viscous damping time.  Derivation:
paper/proofs/bar_riemannS.tex, section "Compression of the m=2 deformation".

Exact linear kinematics (proved in the appendix).  Background: axisymmetric, v0 = Omega(varpi) varpi e_phi.
Perturbation stationary in the frame rotating at Omega_p, Lagrangian displacement xi.  Then
    theta = -D ln n/Dt = -(Omega - Omega_p) d_phi (Delta n / n),   Delta n/n = -div xi = delta n/n + xi.grad ln n,
so a fluid element sees the LAGRANGIAN density change at frequency sigma = 2|Omega - Omega_p|; the naive
estimate uses the Eulerian delta n/n instead and is only an upper reference (Delta n = 0 for an
equilibrium-tide / Riemann-S-type deformation).

Model (stated dependence):
  * deformation shape = l=m=2 f-mode eigenfunction of a cold non-rotating star, relativistic Cowling, frozen
    modulus (via1.modes.fast); angular function Y = sin^2(th) cos 2(phi - Omega_p t).
  * local-frequency approximation: the element at cylindrical radius varpi = r sin(th) sees the pattern at
    sigma(varpi) = 2|Omega(varpi) - Omega_p| (Coriolis and shear corrections to the eigenfunction neglected).
  * rotation law calibrated on Hanauske et al., PRD 96, 043004 (2017), arXiv:1611.07152 (verified): slowly,
    almost uniformly rotating core (Omega/2pi ~ 0.5-1.0 kHz for r <~ 3-7 km), maximum Omega at r ~ 6-8.5 km,
    Kepler-like r^-3/2 outside, Omega_max ~ Omega_2/2 = pi f2, Omega_max/2pi = 1.02-1.63 kHz (their Table 2).
  * dissipation ceiling per unit volume: (sigma/4) Delta M |Delta n/n|^2 (max over relaxation rates of the
    linear Debye response; = rate-independent local bound of Sec. II).
  * damping time of the amplitude: tau = 2E / Edot_max with 2E = int sigma^2 (eps+P)|xi|^2 dV ("fluid-frame"
    energy proxy) or with sigma -> 2 Omega_p ("inertial" energy).
  * GW comparison: L_GW = (32/5) Omega_p^6 (I_xx - I_yy)^2 for the same pattern (quadrupole formula), so
    L_GW / Edot_max is independent of the amplitude and of the energy normalisation.
Outputs: results/remnant_audit_bar.csv, results/remnant_audit_bar_summary.json, figures/remnant_audit_bar.pdf
"""
from __future__ import annotations

import csv
import itertools
import json

import numpy as np

from via1.eos.tables import cold_table, tov_sequence
from via1.modes.core import TabulatedEoS, MEVFM3_TO_KM2, MSUN_KM, C_KM_S, freq_kHz
from via1.modes.fast import Background, make_star, cowling_shoot, real_roots, cowling_integrals
from via1.provenance import save_csv, save_json, RESULTS, ROOT

EOS = ["SLy4", "SLy4_L106", "DD2", "FSU2", "NL3"]
MASSES = (1.8, "0.97Mmax")
# (label, q = Omega_c/Omega_max, r_c [km], r_max [km]) -- Hanauske et al. 2017 Secs. III-V, Table 2
LAWS = [("LS220-M132-like", 0.5 / 1.5, 5.0, 8.0), ("ALF2-M125-like", 0.5 / 1.23, 6.5, 8.5),
        ("ALF2-M135-like", 1.0 / 1.31, 3.0, 7.5)]
OMAX_KHZ = (1.02, 1.31, 1.63)            # Omega_max / 2 pi  (Table 2 min, ALF2-M135, max)
OP_OVER_OMAX = (0.9, 1.0, 1.1)
NSAT = 0.15
NTH = 64


def omega_law(varpi, q, rc, rmax):
    """Omega/Omega_max: uniform core, smoothstep rise to 1 at r_max, Kepler r^-3/2 outside."""
    v = np.asarray(varpi, float)
    s = np.clip((v - rc) / (rmax - rc), 0, 1)
    inner = q + (1 - q) * (3 * s**2 - 2 * s**3)
    return np.where(v <= rmax, inner, (np.maximum(v, 1e-9) / rmax) ** -1.5)


def star_for(model, M_target):
    t = cold_table(model)
    eos = TabulatedEoS.from_MeVfm3(t["P"], t["eps"], t["M_U"], t["M_R"], name=model, P_surf=t["P"][0] * 1.0001)
    seq = tov_sequence(t, npc=40)
    if M_target == "0.97Mmax":
        M_target = 0.97 * seq["Mmax"]
    i = int(np.argmax(seq["M"]))
    Pc = float(np.interp(M_target, seq["M"][: i + 1], seq["Pc"][: i + 1]))
    st = make_star(eos, Pc * MEVFM3_TO_KM2, npts=2001, P_stop_rel=None)
    return t, st, seq["Mmax"]


def fmode(st):
    bg = Background(st)
    R = st.R
    rr = real_roots(lambda w: cowling_shoot(bg, w, 2, "U"), np.linspace(0.3 / R, 1.0 / R, 120))
    w = rr[0]
    I = cowling_integrals(bg, w, 2, "U")
    sl = slice(None, None, 2)
    r = I["r"]
    h, lam, nu, deps, MU, MR = bg.h[sl], bg.lam[sl], bg.nu[sl], bg.depsdr[sl], bg.MU[sl], bg.MR[sl]
    th = I["theta"]                         # = div xi = -Delta n/n
    dn_eul = -th - deps / h * I["xr"]       # Eulerian delta n / n  (T = 0: d eps = h dn/n)
    deps_eul = h * dn_eul
    return dict(w=w, f_kHz=freq_kHz(w), r=r, xr=I["xr"], V=I["V"], Dn_lag=-th, dn_eul=dn_eul, deps=deps_eul,
                h=h, lam=lam, nu=nu, MU=MU, MR=MR, P=bg.P[sl], Qf=1 / I["Qinv_bound"])


def angular_weights(r, sig):
    """sig(varpi) callable; returns per-radius integrals over the sphere of sigma*Y^2, sigma^2*Y^2,
    sigma^2*|grad Y|^2 with Y = sin^2(th) exp(2i phi) and Y^2 denoting |Y|^2.
    These are peak amplitudes. The cycle average is included in the power law."""
    x, wq = np.polynomial.legendre.leggauss(NTH)          # x = cos th
    s2 = 1 - x**2
    S = sig(np.sqrt(s2)[None, :] * r[:, None])
    A1 = 2 * np.pi * np.sum(wq * S * s2**2, axis=1)
    A2 = 2 * np.pi * np.sum(wq * S**2 * s2**2, axis=1)
    A3 = 2 * np.pi * np.sum(wq * S**2 * 4 * s2 * (1 + x**2), axis=1)
    return A1, A2, A3


def damping(fm, sig, Op, dM, use="lag"):
    r = fm["r"]
    A = fm["Dn_lag"] if use == "lag" else fm["dn_eul"]
    A1, A2, A3 = angular_weights(r, sig)
    wD = np.exp((fm["lam"] + fm["nu"]) / 2) * r**2
    wK = fm["h"] * np.exp((fm["lam"] - fm["nu"]) / 2) * r**2
    Edot = np.trapezoid(wD * dM * A**2 * A1, r) / 4                                  # km^-1 [xi]^2 ... per km
    twoE_sig = np.trapezoid(wK * (np.exp(fm["lam"]) * fm["xr"]**2 * A2 + fm["V"]**2 / r**2 * A3), r)
    # Integral of |Y|^2 for the travelling wave. The instantaneous
    # quadrupole projects Re(Y) onto Re(Y), giving half this weight.
    norm = 32 * np.pi / 15
    twoE_in = (2 * Op) ** 2 * norm * np.trapezoid(wK * (np.exp(fm["lam"]) * fm["xr"]**2 + 6 * fm["V"]**2 / r**2), r)
    dI = (norm / 2) * np.trapezoid(fm["deps"] * r**4, r)
    LGW = 32 / 5 * Op**6 * dI**2
    km2s = 1 / C_KM_S
    return dict(tau_sig_ms=1e3 * twoE_sig / Edot * km2s, tau_in_ms=1e3 * twoE_in / Edot * km2s,
                tauGW_sig_ms=1e3 * twoE_sig / LGW * km2s, tauGW_in_ms=1e3 * twoE_in / LGW * km2s,
                LGW_over_Edot=LGW / Edot)


def dM_profiles(t, fm):
    """Delta M along the star (km^-2): cold; 'hot max' = max(T=0, T=10, T=30 transparent) for 1-3 n_sat;
    'envelope stress' = additionally Delta M = 0.184 M_R wherever n < n_sat (incl. crust)."""
    n_r = np.interp(np.log(fm["P"] / MEVFM3_TO_KM2), np.log(t["P"]), t["n"])
    cold = fm["MU"] - fm["MR"]
    mic = list(csv.DictReader(l for l in open(RESULTS / "sims_audit_microT.csv") if not l.startswith("#")))
    m = t["model"]
    rs = [r for r in mic if r["model"] == m]
    hot = cold.copy()
    if rs:
        nn = np.array([float(r["n"]) for r in rs])
        mx = np.array([max(float(r["dM_T0"]), float(r["dM_T10"]), float(r["dM_T30_transp"])) for r in rs])
        inr = (n_r >= nn[0]) & (n_r <= nn[-1])
        hot[inr] = np.maximum(cold[inr], np.interp(n_r[inr], nn, mx) * MEVFM3_TO_KM2)
    env = hot.copy()
    low = n_r < NSAT
    env[low] = np.maximum(env[low], 0.184 * fm["MR"][low])
    return dict(cold=cold, hot=hot, envelope=env), n_r


def run():
    rows = []
    for model, Mt in itertools.product(EOS, MASSES):
        t, st, Mmax = star_for(model, Mt)
        fm = fmode(st)
        dMs, n_r = dM_profiles(t, fm)
        wK = fm["h"] * np.exp((fm["lam"] - fm["nu"]) / 2) * fm["r"]**2
        kappa = np.sqrt(np.trapezoid(wK * fm["Dn_lag"]**2, fm["r"]) / np.trapezoid(wK * fm["dn_eul"]**2, fm["r"]))
        base = dict(model=model, M=st.M / MSUN_KM, R_km=st.R, nc=float(n_r[0]), ff_kHz=fm["f_kHz"], Qf_uniform=fm["Qf"],
                    kappa_lag_over_eul=kappa)
        print(base, flush=True)
        for (law, q, rc, rmax), omk, opr in itertools.product(LAWS, OMAX_KHZ, OP_OVER_OMAX):
            Om = 2 * np.pi * omk * 1e3 / C_KM_S           # km^-1
            Op = opr * Om
            sig = lambda v: 2 * np.abs(Om * omega_law(v, q, rc, rmax) - Op)
            for dmk, dM in dMs.items():
                core = (n_r >= NSAT).astype(float)
                for use, amp, w in (("lag", "Lagrangian", 1.0), ("lag", "Lagrangian,core", core),
                                    ("eul", "Eulerian(naive),core", core)):
                    if dmk == "envelope" and amp != "Lagrangian":
                        continue
                    d = damping(fm, sig, Op, dM * w, use)
                    rows.append(dict(base, law=law, Omax_kHz=omk, Op_over_Omax=opr, f2_kHz=2 * opr * omk,
                                     dM_profile=dmk, amplitude=amp, **d))
    params = dict(eos=EOS, masses=MASSES, laws=LAWS, Omax_kHz=OMAX_KHZ, Op_over_Omax=OP_OVER_OMAX, nth=NTH,
                  source_rotation="Hanauske et al. 2017 arXiv:1611.07152 Secs. III-VI, Table 2")
    save_csv("remnant_audit_bar.csv", rows, __file__, params)
    summ = summarize(rows)
    save_json("remnant_audit_bar_summary.json", summ, __file__, params)
    figure(rows)
    return rows, summ


def summarize(rows):
    out = {}
    for amp in ("Lagrangian", "Lagrangian,core", "Eulerian(naive),core"):
        for dmk in ("cold", "hot", "envelope"):
            rs = [r for r in rows if r["amplitude"] == amp and r["dM_profile"] == dmk]
            if not rs:
                continue
            ts = np.array([r["tau_sig_ms"] for r in rs]); ti = np.array([r["tau_in_ms"] for r in rs])
            g = np.array([r["LGW_over_Edot"] for r in rs])
            out[f"{amp}|{dmk}"] = dict(tau_sig_ms_min=float(ts.min()), tau_sig_ms_median=float(np.median(ts)),
                                       tau_sig_ms_max=float(ts.max()), tau_in_ms_min=float(ti.min()),
                                       tau_in_ms_max=float(ti.max()), LGW_over_Edot_min=float(g.min()),
                                       LGW_over_Edot_median=float(np.median(g)),
                                       argmin=min(rs, key=lambda r: r["tau_sig_ms"]))
    rs = [r for r in rows if r["amplitude"] == "Lagrangian" and r["dM_profile"] == "cold"]
    out["tauGW_sig_ms_range"] = [float(min(r["tauGW_sig_ms"] for r in rs)), float(max(r["tauGW_sig_ms"] for r in rs))]
    out["tauGW_in_ms_range"] = [float(min(r["tauGW_in_ms"] for r in rs)), float(max(r["tauGW_in_ms"] for r in rs))]
    out["kappa_range"] = [float(min(r["kappa_lag_over_eul"] for r in rows)), float(max(r["kappa_lag_over_eul"] for r in rows))]
    out["stars"] = sorted({(r["model"], round(r["M"], 3), round(r["R_km"], 2), round(r["ff_kHz"], 3),
                            round(r["Qf_uniform"], 1)) for r in rows})
    return out


def figure(rows):
    """Fig. 5: (a) rotation laws; (b) lower bound on the bulk-viscous damping time with the
    relativistic Cowling (small filled symbols) and the full-GR (open circles) f-mode eigenfunction, the naive Eulerian
    amplitude (crosses, Cowling, n >= n_sat) and the GW damping time (black squares); (c) L_GW / Edot_max, the
    quantity quoted in the text, Cowling vs full GR.  Full-GR values: results/remnant_rev4_modes_bar_GR.csv
    (src/via1/remnant/bar_fullgr.py); Cowling and Eulerian values: results/remnant_audit_bar.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                         "xtick.direction": "in", "ytick.direction": "in"})
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.5))
    v = np.linspace(0, 20, 400)
    for (law, q, rc, rmax), c in zip(LAWS, ("C0", "C1", "C2")):
        axs[0].plot(v, omega_law(v, q, rc, rmax), color=c, lw=0.9, label=law)
        axs[0].plot(v, 2 * np.abs(omega_law(v, q, rc, rmax) - 1), color=c, lw=0.7, ls="--")
    axs[0].set_xlabel(r"$\varpi$ [km]"); axs[0].set_ylabel(r"$\Omega/\Omega_{\max}$ (solid), $\sigma/\Omega_p$ (dashed)")
    axs[0].legend(fontsize=5.5, frameon=False)
    gp = RESULTS / "remnant_rev4_modes_bar_GR.csv"
    gr = list(csv.DictReader(l for l in open(gp) if not l.startswith("#"))) if gp.exists() else []
    f = lambda r, k: float(r[k])
    cols = (("cold", "C0"), ("hot", "C3"), ("envelope", "C2"))
    stress = {"SLy4_L106"}
    # (b) damping times
    rs = [r for r in rows if r["amplitude"] == "Eulerian(naive),core" and r["model"] not in stress]
    axs[1].scatter([r["f2_kHz"] for r in rs], [r["tau_in_ms"] for r in rs], s=3, marker="x", color="0.6", lw=0.4,
                   label="Eulerian (Cowling)")
    for dmk, c in cols:
        g = [r for r in gr if r["amplitude"] == "Lagrangian" and r["dM_profile"] == dmk and r["set"] == "physical"]
        axs[1].scatter([f(r, "f2_kHz") for r in g], [f(r, "tau_in_ms_Cow") for r in g], s=2, marker="o", color=c,
                       alpha=0.35, lw=0)
        axs[1].scatter([f(r, "f2_kHz") for r in g], [f(r, "tau_in_ms_GR") for r in g], s=5, marker="o",
                       facecolors="none", edgecolors=c, lw=0.5, label=rf"{dmk} $\Delta M$")
    g = [r for r in gr if r["amplitude"] == "Lagrangian" and r["dM_profile"] == "cold" and r["set"] == "physical"]
    axs[1].scatter([f(r, "f2_kHz") for r in g], [f(r, "tauGW_in_ms_GR") for r in g], s=3, marker="s", color="k",
                   label="GW (full GR)")
    axs[1].scatter([], [], s=5, marker="o", facecolors="none", edgecolors="k", lw=0.5, label="full GR")
    axs[1].scatter([], [], s=2, marker="o", color="k", alpha=0.35, lw=0, label="rel. Cowling")
    axs[1].set_yscale("log"); axs[1].set_xlabel(r"$f_2=\Omega_p/\pi$ [kHz]"); axs[1].set_ylabel(r"$\tau_{\rm visc}$, $\tau_{\rm GW}$ [ms]")
    axs[1].legend(fontsize=5, frameon=False, ncol=2, loc="upper center", columnspacing=0.7, handlelength=1, handletextpad=0.4)
    axs[1].set_ylim(top=3e7)
    # (c) L_GW / Edot_max
    for dmk, c in cols:
        g = [r for r in gr if r["amplitude"] == "Lagrangian" and r["dM_profile"] == dmk and r["set"] == "physical"]
        axs[2].scatter([f(r, "f2_kHz") for r in g], [f(r, "LGW_over_Edot_Cow") for r in g], s=2, marker="o",
                       color=c, alpha=0.35, lw=0)
        axs[2].scatter([f(r, "f2_kHz") for r in g], [f(r, "LGW_over_Edot_GR") for r in g], s=5, marker="o",
                       facecolors="none", edgecolors=c, lw=0.5)
    g = [r for r in gr if r["amplitude"] == "Lagrangian" and r["set"] == "stress"]
    axs[2].scatter([f(r, "f2_kHz") for r in g], [f(r, "LGW_over_Edot_GR") for r in g], s=6, marker="D",
                   facecolors="none", edgecolors="0.5", lw=0.5, label=r"SLy4$_{L106}$ (stress), full GR")
    axs[2].scatter([], [], s=5, marker="o", facecolors="none", edgecolors="k", lw=0.5, label="full GR")
    axs[2].scatter([], [], s=2, marker="o", color="k", alpha=0.35, lw=0, label="rel. Cowling")
    axs[2].axhline(1.0, color="k", lw=0.6)
    axs[2].set_yscale("log"); axs[2].set_xlabel(r"$f_2=\Omega_p/\pi$ [kHz]")
    axs[2].set_ylabel(r"$L_{\rm GW}/\dot E_{\max}$")
    axs[2].legend(fontsize=5, frameon=False, loc="upper left")
    for i, ax in enumerate(axs):
        ax.set_title("(%s)" % "abc"[i], loc="left", fontsize=7, pad=2)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "remnant_audit_bar.pdf")
    fig.savefig(ROOT / "figures" / "remnant_audit_bar.png", dpi=200)


def figure_from_csv():
    """Redraw the figure from results/remnant_audit_bar.csv (no recomputation)."""
    from via1.eos.analysis_phase3 import _pure_python_fonttools
    _pure_python_fonttools()
    rows = list(csv.DictReader(l for l in open(RESULTS / "remnant_audit_bar.csv") if not l.startswith("#")))
    num = lambda v: float(v) if v.replace(".", "", 1).replace("e", "", 1).replace("-", "").replace("+", "").isdigit() else v
    rows = [{k: num(v) for k, v in r.items()} for r in rows]
    figure(rows)


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure_from_csv()
        raise SystemExit
    rows, s = run()
    print(json.dumps({k: v for k, v in s.items()}, indent=1, default=str)[:8000])
