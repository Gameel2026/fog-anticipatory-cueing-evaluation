import os, sys, json
sys.argv = ["x", "none"]
import numpy as np, pandas as pd
src = open("devcheck_published.py").read().rsplit('{"check": check', 1)[0]; exec(compile(src, "devcheck_published.py", "exec"))


def one(c, a, b):
    k = ("t", c)
    if k not in CACHE:
        p = Pub(c); CACHE[k] = (p, gens(p), m4.FastRefs(p.ev, cohort_meta(c)["act_ref"].to_numpy(), p.el))
    p, G, R = CACHE[k]; ev = p.ev; ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]; rows = []
    for g in ("G-DET", "G0"):
        for rep in range(a, b):
            rng = np.random.default_rng([77, COH.index(c), len(g), rep]); cue = G[g](rng); f = lambda x, m: 100 * m3.timely_flags(ev, x[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok, merged=m).mean()
            S = [R.surrogate_values(ref, cue, rng) for _ in range(100)]
            for l, m in (("merged", True), ("single runs", False)):
                N = np.array([f(x, m) for x in S]); o = f(cue[R.need], m); rows.append({"cohort": c, "generator": g, "rule": l, "reference": ref, "observed": o, "chance": N.mean(), "rejected": (1 + (N >= o).sum()) / 101 <= 0.05})
    return rows


T = pd.DataFrame([x for r in Parallel(n_jobs=5)(delayed(one)(c, a, a + 20) for c in COH for a in range(0, 100, 20)) for x in r]); T["diff"] = T.observed - T.chance
S = T.groupby(["cohort", "reference", "rule", "generator"], sort=False)[["observed", "chance", "diff", "rejected"]].mean().reset_index(); S.to_csv(os.path.join(OUT, "detector_null_timely.csv"), index=False); print(S.round(2).to_string(index=False))
