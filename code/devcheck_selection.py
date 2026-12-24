import os, sys
MODE = sys.argv[1]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import devcheck_inflation as di
from devcheck_ctl import OUTC

COH = ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc"); SEEDS = (42, 1, 2, 3, 4); N = ("D*", "HGB-D", "A", "H"); OUT = os.path.join("results_devcheck", "cascade3")


def raw():
    R = []
    for c in COH:
        for s in SEEDS:
            T = pd.read_csv(os.path.join(OUTC, c, f"seed{s}", "terms_inflation.csv")); T = T[(T.variant == "burden") & (T.key == "primary") & T.controller.isin(list(di.CTL))]
            for q, l in (("timely_raw", "single cue runs"), ("timely_lead1", "merged deliveries")):
                R.append(pd.DataFrame({"cohort": c, "seed": s, "controller": T.controller.map(di.CTL), "rule": l, "subject": T.subject, "episodes": T.episodes, "credited": T[q]}))
    return pd.concat(R)


def table(D):
    rng = np.random.default_rng(2026); rows = []
    for u, G in D.groupby("rule", sort=False):
        M = G.groupby(["cohort", "subject", "controller"], sort=False).agg(e=("episodes", "mean"), k=("credited", "mean")).unstack("controller")
        for lab, cl in [(c, [c]) for c in COH] + [("original five", COH[:5]), ("two further", COH[5:]), ("seven", COH)]:
            m = M.loc[list(cl)]; e = m["e"]["H"].to_numpy(); k = m["k"][list(N)].to_numpy(); v = 100 * k.sum(0) / e.sum(); g = m.index.get_level_values(0).to_numpy(); B = []
            ix = [np.flatnonzero(g == c) for c in cl]
            for _ in range(4000):
                b = np.concatenate([rng.choice(i, len(i)) for i in ix]); B.append(k[b].sum(0) / max(e[b].sum(), 1))
            w = np.argmax(np.array(B), 1); sh = np.bincount(w, minlength=4) / len(w); per = G[G.cohort.isin(cl)].groupby(["seed", "controller"]).credited.sum().unstack()[list(N)].to_numpy().argmax(1)
            rows.append({"rule": u, "set": lab, **dict(zip(N, v)), "selected": N[int(np.argmax(v))], **{f"share {n}": x for n, x in zip(N, sh)}, "share pre-FoG target": sh[2] + sh[3], "seeds selecting": " ".join(N[i] for i in per)})
    return pd.DataFrame(rows)


D = raw() if MODE == "raw" else pd.read_csv(os.path.join("results_devcheck", "published_rules", "scores_by_participant.csv"))
T = table(D); T.to_csv(os.path.join(OUT, f"selection_{MODE}.csv"), index=False); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30); print(T.round(2).to_string(index=False))
