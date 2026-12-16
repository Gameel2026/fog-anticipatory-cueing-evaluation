import os
import numpy as np, pandas as pd
from devcheck_ctl import COHORTS, cohort_meta, full_ev, mb

rows = []
for c in COHORTS:
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    y2 = meta["y2"].to_numpy()
    n = len(meta); fog = int((y2 == 2).sum())
    seg = meta.groupby(["subject", "seg"]).size()
    ep = len(esi)
    epl = []
    for _, idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
        f = y2[idx] == 2
        e = np.flatnonzero(np.diff(np.r_[0, f.astype(np.int8), 0]))
        epl += list((e[1::2] - e[::2]) * 0.5)
    med = meta["med"].astype(str).value_counts().to_dict() if "med" in meta else {}
    ft = meta.loc[y2 == 2, "fog_type"].value_counts().to_dict() if "fog_type" in meta else {}
    rows.append({"cohort": c, "participants": meta["subject"].nunique(), "segments": len(seg), "hours": n * 0.5 / 3600,
                 "episodes": ep, "episodes_epl": len(epl), "fog_time_%": 100 * fog / n, "episode_median_s": float(np.median(epl)),
                 "episode_iqr_s": f"{np.percentile(epl, 25):.1f}-{np.percentile(epl, 75):.1f}", "zone_time_%": 100 * float(ev.zone.mean()),
                 "med": med, "fog_type_windows": ft, "cols": list(meta.columns)})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join("paper_v2", "data", "table1_cohorts.csv"), index=False)
