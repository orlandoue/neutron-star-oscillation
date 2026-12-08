"""Validation of the finite-T beta-equilibrium shift mu_Delta against Alford, Haber, Harris & Zhang,
arXiv:2108.03324, Fig. 4 (IUF EoS, T = 1, 3, 5 MeV, n_0 = 0.16 fm^-3), using our own IU-FSU (=IUF,
Fattoyev et al. 2010, arXiv:1008.3030 Table I) finite-T RMF and via1.eos.urca.

Reference values: READ BY EYE from the published figure (PDF of arXiv:2108.03324v3, Fig. 4), at the plotted
markers, estimated reading uncertainty +-0.5 MeV.  They are a visual digitisation, not tabulated numbers.

    python -m via1.eos.audit_ah_validate [--quick]
Writes results/eos_audit_AH_IUF.csv (+ convergence rows) with provenance.
"""
from __future__ import annotations
import os, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool

# AHHZ21 Fig. 4, read by eye (MeV); keys n/n0
AHHZ_FIG4_IUF = {
    5.0: {1.0: 15.8, 1.5: 14.9, 2.0: 15.7, 2.5: 17.2, 3.0: 18.3, 3.5: 18.7, 4.0: 17.8, 4.5: 14.0, 5.0: 10.6,
          5.5: 8.9, 6.0: 8.3},
    3.0: {1.0: 8.0, 1.5: 6.9, 2.0: 8.2, 2.5: 10.2, 3.0: 12.0, 3.5: 12.9, 4.0: 12.4, 4.5: 6.8, 5.0: 4.5,
          5.5: 3.7, 6.0: 3.0},
    1.0: {1.0: 0.0, 1.5: 0.0, 2.0: 0.0, 2.5: 0.8, 3.0: 2.8, 3.5: 4.9, 4.0: 4.0, 4.5: 1.3, 5.0: 0.9,
          5.5: 0.5, 6.0: 0.5},
}
READ_UNC = 0.5


def _job(args):
    warnings.filterwarnings("ignore")
    model, r, T, quad = args
    from .tables import get_matter
    from .urca import mu_delta
    m = get_matter(model, "npe")
    t0 = time.time()
    d, info = mu_delta(m, 0.16 * r, T, quad=quad, return_info=True)
    return dict(model=model, n_n0=r, T=T, mu_Delta=d, Yp=float(info["Y"][0]),
                dU_nd=info["dU_nd"], dU_ec=info["dU_ec"], mU_nd=info["mU_nd"], mU_ec=info["mU_ec"],
                quad=str(quad or "default"), seconds=time.time() - t0)


def main(quick=False):
    from ..provenance import save_csv
    jobs = []
    for T, ref in AHHZ_FIG4_IUF.items():
        for r in ref:
            jobs.append(("IUFSU", r, T, None))
    # quadrature convergence at three points
    fine = dict(n_out=96, P_in=32, nt=6)
    for r, T in ((2.0, 3.0), (4.0, 1.0), (5.0, 5.0)):
        jobs.append(("IUFSU", r, T, fine))
    if quick:
        jobs = jobs[:3]
    with Pool(int(os.environ.get("VIA1_NPROC", "10"))) as p:
        rows = p.map(_job, jobs, chunksize=1)
    for row in rows:
        ref = AHHZ_FIG4_IUF.get(row["T"], {}).get(row["n_n0"], np.nan)
        row["AHHZ_fig4_read"] = ref
        row["diff"] = row["mu_Delta"] - ref
    save_csv("eos_audit_AH_IUF.csv", rows, __file__,
             dict(reference="arXiv:2108.03324 Fig.4 read by eye, +-%.1f MeV" % READ_UNC, n0=0.16))
    for row in rows:
        print(row["n_n0"], row["T"], round(row["mu_Delta"], 2), row["AHHZ_fig4_read"], row["quad"], flush=True)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
