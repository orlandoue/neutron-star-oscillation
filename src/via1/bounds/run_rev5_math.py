"""convention dependence of K_2 < 1. Writes
results/rev5_math_k2_convention.csv (same physical cycle, two strain conventions) and
results/rev5_math_k2_convention_summary.json (Arb certificate for gamma = exp(kappa sin), point values, comparison).
Run: PYTHONPATH=src python -m via1.bounds.run_rev5_math"""
from __future__ import annotations
import json
from via1.provenance import save_json, save_csv, RESULTS
from via1.bounds.rev5_k2_convention import point_table, certify_exp, cycle, K2_exp_float
from via1.bounds.k2_power import K2_mp

SCRIPT = "src/via1/bounds/run_rev5_math.py"


def main():
    rows = point_table()
    save_csv("rev5_math_k2_convention.csv", rows, SCRIPT, dict(N=4096, Qs=[1.6, 2.7, 3.7, 4.7, 4.8], As=[0.1, 0.2, 0.3]))
    cert03 = certify_exp(kmax="1.44")
    cert01 = certify_exp(kmax="0.48")
    # previously certified lower bound (Round 4, 1600 q-cells) for the power-law profile, read from its own result file
    k2arb = json.load(open(RESULTS / "rev4_math_k2_arb.json"))
    pts = {}
    for Q in (2.7, 4.7, 4.8):
        A = 0.3
        pts[f"Q{Q}_A0.3"] = dict(
            K2_power_lincycle_linconv=float(K2_mp(Q, A)),
            K2_exp_logcycle_logconv=K2_exp_float(Q * A),
            R_lincycle_logconv=cycle("lin", Q, A, "log")["R"],
            R_logcycle_linconv=cycle("log", Q, A, "lin")["R"],
            c2A2=-Q * A * A / 8)
    summary = dict(
        certificate_exp_A0p3=cert03, certificate_exp_A0p1=cert01,
        points=pts,
        rev4_power_certificate_source="results/rev4_math_k2_arb.json",
        rev4_power_certificate_keys=sorted(k for k in (k2arb.get("data", k2arb)).keys())[:20],
        note=("R = Theorem-B' ceiling / [(pi/2) DeltaM A_1^2], A_1 = first harmonic of the strain variable used in (B1). "
              "Same physical cycle, the two conventions differ by O(A^2) (up to 6% at Q=4.8, A=0.3), the same order as "
              "K_2-1 = -Q A^2/8 + ... and as the neglected chemical anharmonicity (factors 1.004-1.21 at A_s=0.1, <=1.71 at 0.3)."))
    save_json("rev5_math_k2_convention_summary.json", summary, SCRIPT, dict(prec=256, method="monotonicity"))
    print(json.dumps(dict(cert03=cert03, cert01=cert01, points=pts), indent=1, default=float))


if __name__ == "__main__":
    main()
