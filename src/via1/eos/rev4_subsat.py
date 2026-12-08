"""relaxation strength below saturation, 0.02 <= n_B <= n_sat, at T = 1, 5, 10 MeV,
neutrino-transparent npe matter, from CompOSE 3D tables that include nuclei / NSE below saturation.

Tables (not in the repository; untrusted data, only numbers are parsed):
  SFHo, HS(DD2): VIA1_COMPOSE_DIR/{sfho,dd2}  (provenance in compose.py; downloaded again 2026-12-01 from
                 compose.obspm.fr/download/3D/Hempel_SchaffnerBielich/{sfho_compose,hs_dd2_compose}/with_electrons/;
                 SFHo sha256 e72da328... (differs from the published checksum, as in Phase 3), DD2 46cea8c8... (match)).
  TNTYST       : VIA1_TNTYST_DIR/3D (rev3_tntyst_table.py).
Physics: the composition variable is Y_q (= Y_e by charge neutrality; nuclei, alphas and free nucleons are in NSE /
the table's equilibrium at fixed (n_B, T, Y_q)), so the only slow variable is Y_q and the beta affinity is
delta mu = mu_n - mu_p - mu_e = -mu_l (CompOSE convention; free nucleon chemical potentials equal the nuclear ones
in NSE).  Moduli are ISENTROPIC (s/n_B fixed): M_U at fixed (s, Y_q), M_R along transparent beta equilibrium
(naive delta mu = 0) at fixed s; Delta M = Schur complement (via1.eos.matter), cross-checked with A^2/|B|.
Quality flags: FD-step spread (rel 0.01, 0.03, 0.1), |A^2/B / Schur - 1|.  Near the cluster/uniform boundary the
table derivatives jump; points within one FD step of it are flagged.
Cluster boundary: from eos.compo, mass fraction of heavy nuclei X_h = A Y_h (quadruples) and of light clusters
X_l = sum A_i Y_i over pair indices i >= 1000 (CompOSE index 1000 A + Z; checked by the sum
Y_n + Y_p + X_l + X_h = 1), linearly interpolated in Y_q to Y_eq(n, T) at the table T node closest to T.

    VIA1_COMPOSE_DIR=... VIA1_TNTYST_DIR=... PYTHONPATH=src .venv/Scripts/python -m via1.eos.rev4_subsat [names]
Output: results/eos_rev4_micro_subsat.csv, results/eos_rev4_micro_subsat_boundary.csv
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import numpy as np
from .compose import CompOSEMatter
from ..provenance import save_csv

TS = (1.0, 5.0, 10.0)
RELS = (0.01, 0.03, 0.1)
NGRID = tuple(np.round(np.geomspace(0.02, 0.16, 13), 5)) + (0.15,)


def tables():
    """name -> (CompOSEMatter name, base dir) for the tables that are present."""
    out = {}
    cd = os.environ.get("VIA1_COMPOSE_DIR", "")
    for nm in ("sfho", "dd2"):
        # the raw eos.thermo or its cache thermo.npz (compose.load_table) is enough
        if cd and any((Path(cd) / nm / f).exists() for f in ("eos.thermo", "thermo.npz")):
            out[nm] = (nm, cd)
    td = os.environ.get("VIA1_TNTYST_DIR", "")
    if td and (Path(td) / "3D" / "eos.thermo").exists():
        out["tntyst"] = ("3D", td)
    return out


def compo_fractions(d, T_targets=TS):
    """Parse eos.compo at the T nodes closest to T_targets. Returns dict with T nodes, nb, yq and arrays
    (nT, nnb, nyq) of Yn, Yp, Xl, Xh. Cached in <d>/compo_rev4.npz."""
    d = Path(d)
    cache = d / "compo_rev4.npz"
    Tg = np.loadtxt(d / "eos.t", skiprows=2); nb = np.loadtxt(d / "eos.nb", skiprows=2)
    yq = np.loadtxt(d / "eos.yq", skiprows=2)
    iTs = sorted({int(np.argmin(np.abs(np.log(Tg) - np.log(t)))) + 1 for t in T_targets})
    if cache.exists():
        z = np.load(cache)
        if list(z["iT"]) == iTs:
            return {k: z[k] for k in z.files}
    sh = (len(iTs), len(nb), len(yq))
    A = {k: np.full(sh, np.nan) for k in ("Yn", "Yp", "Xl", "Xh")}
    pos = {it: k for k, it in enumerate(iTs)}
    with open(d / "eos.compo") as f:
        for line in f:
            p = line.split()
            it = int(p[0])
            if it not in pos:
                continue
            k = pos[it]; i = int(p[1]) - 1; j = int(p[2]) - 1
            npair = int(p[4]); q = 5
            yn = ypr = xl = 0.0
            for _ in range(npair):
                idx = int(p[q]); val = float(p[q + 1]); q += 2
                if idx == 10:
                    yn = val
                elif idx == 11:
                    ypr = val
                elif idx >= 1000:
                    xl += (idx // 1000) * val
            nq = int(p[q]); q += 1
            xh = 0.0
            for _ in range(nq):
                Aq, Yq_ = float(p[q + 1]), float(p[q + 3]); q += 4
                xh += Aq * Yq_
            A["Yn"][k, i, j] = yn; A["Yp"][k, i, j] = ypr; A["Xl"][k, i, j] = xl; A["Xh"][k, i, j] = xh
    out = dict(iT=np.array(iTs), T=Tg[np.array(iTs) - 1], nb=nb, yq=yq, **A)
    np.savez(cache, **out)
    return out


def boundary(m, comp, T_index, T, nlo=0.01, nhi=0.2, tol=1e-4):
    """Heavy-nucleus and light-cluster mass fractions along transparent beta equilibrium at table T node."""
    rows = []
    nb, yq = comp["nb"], comp["yq"]
    for i in np.where((nb >= nlo) & (nb <= nhi))[0]:
        n = float(nb[i])
        try:
            ye = float(m.equilibrium_T(n, T)[0])
        except Exception:
            continue
        xh = float(np.interp(ye, yq, comp["Xh"][T_index, i])); xl = float(np.interp(ye, yq, comp["Xl"][T_index, i]))
        tot = float(np.interp(ye, yq, comp["Yn"][T_index, i] + comp["Yp"][T_index, i]
                              + comp["Xl"][T_index, i] + comp["Xh"][T_index, i]))
        rows.append(dict(n=n, Yeq=ye, Xh=xh, Xl=xl, sum_check=tot))
    # uniform boundary: lowest node above which X_h < tol at all higher nodes in range
    nu = np.nan
    for r in reversed(rows):
        if r["Xh"] < tol:
            nu = r["n"]
        else:
            break
    return rows, nu


def point(m, n, T):
    res = {}
    for rel in RELS:
        res[rel] = m.moduli(n, T, rel=rel)
    o = res[0.03]
    dms = [res[r]["dM"] for r in RELS]
    return dict(Ye=float(o["Y"][0]), sbar=o["sbar"], P=o["P"], M_U=o["M_U"], M_R=o["M_R"], dM=o["dM"],
                dM_AB=o["dM_AB"], dM_over_MR=o["dM"] / o["M_R"], Qloc=o["Qmin"],
                rel_spread=(max(dms) - min(dms)) / max(abs(o["dM"]), 1e-30),
                AB_vs_schur=abs(o["dM_AB"] / o["dM"] - 1) if o["dM"] else np.nan,
                dM_rel001=dms[0], dM_rel01=dms[2])


def run(names=None):
    tabs = tables()
    names = names or list(tabs)
    rows, brows = [], []
    for nm in names:
        if nm not in tabs:
            print("table", nm, "not available: pending"); continue
        tname, base = tabs[nm]
        m = CompOSEMatter(tname, "npe", base=base); m.jac = "fd"
        comp = compo_fractions(Path(base) / tname)
        for T in TS:
            k = int(np.argmin(np.abs(np.log(comp["T"]) - np.log(T))))
            Tn = float(comp["T"][k])
            br, nu = boundary(m, comp, k, Tn)
            for b in br:
                brows.append(dict(eos=nm, T=T, T_node=Tn, **b))
            print(nm, "T", T, "(node", Tn, ") uniform for n >=", nu, flush=True)
            for n in NGRID:
                try:
                    r = point(m, float(n), T)
                except Exception as e:
                    print("skip", nm, T, n, repr(e)); continue
                near = np.isfinite(nu) and abs(np.log(n / nu)) < 0.2
                xh = float(np.interp(np.log(n), np.log([b["n"] for b in br]), [b["Xh"] for b in br])) if br else np.nan
                xl = float(np.interp(np.log(n), np.log([b["n"] for b in br]), [b["Xl"] for b in br])) if br else np.nan
                r = dict(eos=nm, T=T, n=float(n), n_uniform=nu, Xh_at_n=xh, Xl_at_n=xl, near_boundary=bool(near),
                         reliable=bool(r["rel_spread"] < 0.1 and r["AB_vs_schur"] < 0.1 and not near), **r)
                rows.append(r)
                print({kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in r.items()}, flush=True)
    save_csv("eos_rev4_micro_subsat.csv", rows, __file__,
             dict(T=TS, rels=RELS, n=NGRID, regime="transparent npe, isentropic, delta mu = -mu_l",
                  reliable_if="FD spread < 10%, |AB/Schur-1| < 10%, not within d ln n = 0.2 of the uniform boundary"))
    save_csv("eos_rev4_micro_subsat_boundary.csv", brows, __file__,
             dict(note="mass fractions at beta equilibrium, table T node closest to T; X_h = A Y_h, X_l = sum A_i Y_i"))
    return rows, brows


if __name__ == "__main__":
    run(sys.argv[1:] or None)
