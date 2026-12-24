import sys, os
C = sys.argv[1]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_newvalues as nv
from devcheck_newvalues import m3, cohort_meta, full_ev, load_cues, OUTC, ref_of, mixed, SHORT, SEEDS
m = cohort_meta(C); ev = full_ev(m); P = ref_of(C, m, ev); si = np.unique(ev.subj, return_inverse=True)[1]; e = si[ev.es]; ns = si.max() + 1; rows = []
def lead(a, v, lo, hi):
    b = np.where(a.back >= 0, v[np.maximum(a.back, 0)], False); p, s, w = m3.onset_state(a, b); return (p & w & (s >= lo) & (s <= hi)).astype(float)
for sd in SEEDS:
    cs = float(pd.read_csv(os.path.join(OUTC, C, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    for n, s in SHORT.items():
        q = load_cues(C, sd, n)
        for lab, lo, hi in (("1-2 s", 2, 4), ("2.5-4 s", 5, 8), ("0.5 s", 1, 1)):
            o = z = 0.0
            for k, w in mixed(q, cs):
                v = np.asarray(q[k], bool); x = lead(P.at, v, lo, hi); o = o + w * x; z = z + w * np.where(P.ok, P.chance(lead(P.ctrl, v, lo, hi)), x)
            rows.append(pd.DataFrame({"cohort": C, "seed": sd, "s": s, "lead": lab, "i": np.arange(ns), "ep": np.bincount(e, minlength=ns), "obs": np.bincount(e, weights=o, minlength=ns), "null": np.bincount(e, weights=z, minlength=ns)}))
pd.concat(rows).groupby(["cohort", "s", "lead", "i"], sort=False).mean().reset_index().to_csv(f"results_devcheck/newref/tables/lead_{C}.csv", index=False)
