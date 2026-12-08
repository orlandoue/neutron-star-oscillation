"""Cowling f-mode frequencies vs the full-GR empirical fit of Andersson & Kokkotas (1998),
f [kHz] ~ 0.78 + 1.635 sqrt(Mbar/Rbar^3), Mbar = M/1.4 Msun, Rbar = R/10 km (fit coefficients as quoted in
the literature; used here only to size the Cowling error).  Stable branch, 1.2 Msun <= M.
Output: results/modes_cowling_vs_AK98.csv"""
import csv
import numpy as np
from via1.provenance import save_csv, RESULTS

seq = {(r["model"], round(float(r["nc_fm3"]), 6)): r for r in
       csv.DictReader(l for l in open(RESULTS / "modes_eos_sequences.csv") if not l.startswith("#"))}
rows = []
for r in csv.DictReader(l for l in open(RESULTS / "modes_eos_fmode_R.csv") if not l.startswith("#")):
    s = seq[(r["model"], round(float(r["nc_fm3"]), 6))]
    M, R = float(s["M"]), float(s["R_km"])
    if M < 1.2 or r.get("ff_R") in (None, "") or r["model"] == "IUFSU":
        continue
    fit = 0.78 + 1.635 * np.sqrt((M / 1.4) / (R / 10) ** 3)
    rows.append(dict(model=r["model"], M=M, R_km=R, f_cowling_R=float(r["ff_R"]), f_AK98=fit,
                     ratio=float(r["ff_R"]) / fit))
save_csv("modes_cowling_vs_AK98.csv", rows, __file__, {})
x = np.array([r["ratio"] for r in rows]); M = np.array([r["M"] for r in rows])
print("Cowling/AK98: all %.3f-%.3f; M<=1.6: %.3f-%.3f; M>1.6: %.3f-%.3f" % (x.min(), x.max(), x[M <= 1.6].min(),
      x[M <= 1.6].max(), x[M > 1.6].min(), x[M > 1.6].max()))
