import os
import numpy as np, pandas as pd
from devcheck_ctl import cohort_meta, full_ev, OUTC
from devcheck_chancecorr import terms, ci

rows = []
for c in ("tdcsfog", "defog"):
    meta = cohort_meta(c); ev = full_ev(meta); med = meta["med"].to_numpy()
    both = {s for s in ev.subjects if {0, 1} <= set(med[ev.subj == s])}
    em = med[ev.es]; eb = np.isin(ev.subj[ev.es], list(both))
    for st, nm in ((0, "OFF"), (1, "ON")):
        T, _ = terms((c,), "mean", lambda z, st=st: (em == st) & eb); ep = T["ep"] / 100
        a = ci((T["Hobs"] - T["Hnull"]) - (T["D*obs"] - T["D*null"]), ep); u = ci(T["Hobs"] - T["D*obs"], ep)
        rows.append({"cohort": c, "state": nm, "participants": len(ep), "episodes": T["ep"].sum(), "above": a[0], "ab_lo": a[1], "ab_hi": a[2], "ab_p": a[3],
                     "apparent": u[0], "ap_lo": u[1], "ap_hi": u[2], "ap_p": u[3]})
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "on_off_chance_corrected.csv"), index=False); print(R.round(2).to_string(index=False))
