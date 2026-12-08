"""Hot isentropic and trapped (fixed Y_L) beta-equilibrium tables for the modes phase.

    python -m via1.eos.make_mode_tables <model> [s values...]
Writes results/eos_tab_hot_npemu_<model>_s<s>.csv and results/eos_tab_trapped_<model>_YL<YL>_s<s>.csv
(tabulated CompOSE models: npe). Load them with via1.eos.tables.hot_table / trapped_table (cached).
"""
import sys
from .tables import hot_table, trapped_table, TABULATED

if __name__ == "__main__":
    model = sys.argv[1]
    svals = [float(x) for x in sys.argv[2:]] or [1.0, 2.0]
    for s in svals:
        hot_table(model, s=s, muons=model not in TABULATED, use_cache=False, script=__file__)
        print(model, "hot s", s, flush=True)
        for YL in (0.2, 0.3):
            trapped_table(model, YL, s=s, use_cache=False, script=__file__)
            print(model, "trapped", YL, "s", s, flush=True)
