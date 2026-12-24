import sys, os
sys.argv = [sys.argv[0], "none"]
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import devcheck_chancecorr as cc
OUT = os.path.join("results_devcheck", "precision"); os.makedirs(OUT, exist_ok=True)
COH = ("tdcsfog", "daphnet", "multimodal")
SEEDS = cc.SEEDS


def contrasts(T):
    ex = {s: T[s + "obs"] - T[s + "null"] for s in cc.NAMES.values()}
    return {"H - D* above chance": ex["H"] - ex["D*"], "H - chance": ex["H"], "D* - chance": ex["D*"],
            "HGB-D - D* (learner+features)": ex["HGB-D"] - ex["D*"], "H - HGB-D (target)": ex["H"] - ex["HGB-D"]}


per = [cc.terms(COH, s)[0] for s in SEEDS]
ep = per[0]["ep"]; E = ep.sum(); N = len(ep); S = len(SEEDS)
assert all(np.array_equal(p["ep"], ep) for p in per)
Tm = cc.terms(COH, "mean")[0]
rows = []
for q in contrasts(per[0]):
    X = np.stack([contrasts(p)[q] for p in per], axis=1)
    xbar = X.mean(axis=1)
    est = 100 * xbar.sum() / E
    Ys = 100 * X.sum(axis=0) / E
    seed_eff = X.mean(axis=0) - X.mean()
    R = X - xbar[:, None] - seed_eff[None, :]
    s2w = (R ** 2).sum(axis=1) / (S - 1)
    V_int = (100 / E) ** 2 * s2w.sum()
    V_seed1 = Ys.var(ddof=1)
    V_common = max(V_seed1 - V_int, 0.0)
    r = xbar - (est / 100) * ep
    V_boot5 = (100 / E) ** 2 * N / (N - 1) * (r ** 2).sum()
    V_P = max(V_boot5 - V_int / S, 0.0)
    e, lo, hi, p = cc.ci(contrasts(Tm)[q], ep / 100)
    w5 = hi - lo
    se5 = np.sqrt(V_P + (V_common + V_int) / S)
    for k in (1, 5, 10, 20, np.inf):
        se = np.sqrt(V_P + (0 if np.isinf(k) else (V_common + V_int) / k))
        rows.append({"quantity": q, "seeds": k, "est_5seeds": e, "lo_5seeds": lo, "hi_5seeds": hi,
                     "per_seed_estimates": " ".join(f"{y:.2f}" for y in Ys), "V_participant": V_P, "V_seed_common_1seed": V_common,
                     "V_seed_by_participant_1seed": V_int, "seed_share_of_variance_at_5": ((V_common + V_int) / S) / se5 ** 2,
                     "se": se, "se_ratio_to_5": se / se5, "expected_width": w5 * se / se5})
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "seed_variance_pooled3.csv"), index=False)
pd.set_option("display.width", 250)
print(D.round(4).to_string(index=False))
