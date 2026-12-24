import os, json
import numpy as np, pandas as pd
import devcheck_bca as bc
OUT = os.path.join("results_devcheck", "published_rules"); D = pd.read_csv(os.path.join(OUT, "scores_by_participant.csv")); COH = list(dict.fromkeys(D.cohort)); ORIG = [c for c in COH if c not in ("stanford", "abc")]; NEW = ["stanford", "abc"]; N = ("D*", "HGB-D", "A", "H")
W = {**{n: {n: 1} for n in N}, "H - D*": {"H": 1, "D*": -1}, "H - HGB-D": {"H": 1, "HGB-D": -1}, "pre-FoG - detection target": {"A": .5, "H": .5, "D*": -.5, "HGB-D": -.5}}


def ci(num, den, B):
    r = bc.bca(lambda b: 100 * num[b].sum() / max(den[b].sum(), 1), B, len(den)); return f"{r[0]:.1f} [{r[3]:.1f}, {r[4]:.1f}]"


rows = []
for u, G in D.groupby("rule", sort=False):
    M = G.groupby(["cohort", "subject", "controller"], sort=False)[["episodes", "credited", "chance", "identified"]].mean().unstack("controller"); ref = G.drop_duplicates("cohort").set_index("cohort").reference; has = [c for c in COH if isinstance(ref[c], str)]
    for lab, cl in [(c, [c]) for c in COH] + [("original five", ORIG), ("two further", NEW), ("seven", COH), ("all with a valid reference", has)]:
        if not cl:
            continue
        m = M.loc[cl]; m = m[m["episodes"]["H"] > 0]; e = m["episodes"]["H"].to_numpy(); n = len(e); rng = np.random.default_rng(2026); B = [rng.integers(0, n, n) for _ in range(2000)]; ok = all(c in has for c in cl)
        for l, w in W.items():
            x = sum(v * m["credited"][k].to_numpy() for k, v in w.items()); r = {"rule": u, "set": lab, "quantity": l, "credited": ci(x, e, B), "participant mean": round(100 * (x / e).mean(), 1), "episodes": int(e.sum()), "participants": n, "cohorts": " ".join(cl)}
            if ok:
                q = sum(v * m["chance"][k].to_numpy() for k, v in w.items()); r["chance"] = f"{100 * q.sum() / e.sum():.1f}"; r["difference"] = ci(x - q, e, B)
            if l in N and u.startswith("three"):
                r["identified, episode included"] = round(100 * m["identified"][l].sum() / e.sum(), 1)
            if l in N and len(cl) == 1 and ok:
                r["p per seed"] = " ".join(f"{v:.3f}" for v in G[(G.cohort == cl[0]) & (G.controller == l)].groupby("seed", sort=False).p.first())
            rows.append(r)
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "summary.csv"), index=False); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 400)
print(T[["rule", "set", "quantity", "credited", "chance", "difference", "participant mean", "identified, episode included", "p per seed"]].fillna("").to_string(index=False))
