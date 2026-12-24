import os, sys
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_refit as rf
import devcheck_bca as bc
import mx_burden as mb, mx5_anticipation as mx5
from devcheck_ctl import cohort_meta, full_ev, load_cues, OUTC
from joblib import Parallel, delayed
FIVE = ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar"); SEEDS = (42, 1, 2, 3, 4); INV = {v: k for k, v in rf.SHORT.items()}


def one(c):
    ev = full_ev(cohort_meta(c)); si, esi, ns = mb._index(ev); h = np.bincount(si, minlength=ns) * 0.5 / 3600; Z = [mx5.zone_of(ev, p, q) for p, q in mx5.ZONES]; o = {}
    for sd in SEEDS:
        cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
        for s in ("H", "HGB-D"):
            q = load_cues(c, sd, INV[s]); ks = [k for k in q if k[0] == "burden"]; xs = [float(np.asarray(q[k]).mean()) for k in ks]
            for z in range(len(Z)):
                o[s, z] = o.get((s, z), 0) + mx5.interp_counts(xs, [mb.false_deliveries(ev, q[k], Z[z]) for k in ks], cs) / 5
    return h, o


if __name__ == "__main__":
    T = Parallel(n_jobs=5)(delayed(one)(c) for c in FIVE); h = np.concatenate([t[0] for t in T]); R = []; n = len(h)
    for z, (p, q) in enumerate(mx5.ZONES):
        a, b = (np.concatenate([t[1][s, z] for t in T]) for s in ("H", "HGB-D")); rng = np.random.default_rng(2026); B = [rng.integers(0, n, n) for _ in range(2000)]; r = bc.bca(lambda i: (a[i] - b[i]).sum() / max(h[i].sum(), 1e-9), B, n); R.append({"pre s": p / 2, "post s": q / 2, "H per h": a.sum() / h.sum(), "HGB-D per h": b.sum() / h.sum(), "est": r[0], "lo": r[3], "hi": r[4]})
    R = pd.DataFrame(R); R.to_csv(os.path.join("results_devcheck", "v19", "zone_cost.csv"), index=False); print(R.round(2).to_string())
