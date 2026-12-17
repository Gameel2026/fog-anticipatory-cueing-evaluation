import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from devcheck_eqterms import *
sys.argv = sys.argv[:1] + ["x"]
import devcheck_chancecorr as cc
import mx_burden as mb


def bca(stat, B, n):
    est = stat(np.arange(n)); tb = np.array([stat(b) for b in B])
    z0 = norm.ppf(np.clip((tb < est).mean() + 0.5 * (tb == est).mean(), 1e-6, 1 - 1e-6))
    jk = np.array([stat(np.delete(np.arange(n), i)) for i in range(n)]); dm = jk.mean() - jk
    a = (dm ** 3).sum() / (6 * ((dm ** 2).sum()) ** 1.5) if (dm ** 2).sum() > 0 else 0.0
    q = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in norm.ppf([0.025, 0.975])]
    return est, np.quantile(tb, q[0]), np.quantile(tb, q[1])


rows = []
check3 = None
for scope, coh in (("3 cohorts", cc.COH[:3]), ("5 cohorts", cc.COH)):
    for sd in list(cc.SEEDS) + ["mean"]:
        T, _ = cc.terms(coh, sd); ep = T["ep"] / 100
        ex = {s: T[s + "obs"] - T[s + "null"] for s in cc.NAMES.values()}
        for lab, d in (("H - D* above chance", ex["H"] - ex["D*"]), ("H - D* apparent", T["Hobs"] - T["D*obs"]), ("HGB-D - D* above chance", ex["HGB-D"] - ex["D*"]), ("H - HGB-D above chance", ex["H"] - ex["HGB-D"])):
            e, lo, hi, p = cc.ci(d, ep); rows.append({"scope": scope, "seed": sd, "quantity": lab, "est": e, "lo": lo, "hi": hi, "p": p, "participants": len(ep), "episodes": T["ep"].sum()})
for sd in list(cc.SEEDS) + ["mean"]:
    ds, es, per = [], [], {}
    for c in cc.COH[:3]:
        T, _ = cc.terms((c,), sd); E = T["ep"].sum()
        for lab, d in (("H - D* above chance", (T["Hobs"] - T["Hnull"]) - (T["D*obs"] - T["D*null"])), ("H - D* apparent", T["Hobs"] - T["D*obs"])):
            per.setdefault(lab, []).append((d / (3 * E), T["ep"] / (3 * E) / 100, 100 * d.sum() / E))
    for lab, L in per.items():
        d = np.concatenate([x[0] for x in L]); e = np.concatenate([x[1] for x in L])
        est, lo, hi, p = cc.ci(d, e)
        rows.append({"scope": "3 cohorts, cohort-weighted", "seed": sd, "quantity": lab, "est": est, "lo": lo, "hi": hi, "p": p, "cohort terms": " ".join(f"{x[2]:.2f}" for x in L)})
A = pd.DataFrame(rows); A.to_csv(os.path.join(OUTR, "five_cohorts_and_weighting.csv"), index=False)
pd.set_option("display.width", 250); print(A[A.seed == "mean"].round(3).to_string(index=False))
print(A[(A.quantity == "H - D* above chance")].pivot_table(index="scope", columns="seed", values="est", aggfunc="first").round(2).to_string())
pool = {"H/A": ([], []), "HGB-D/D*": ([], [])}
for c in COH6:
    if c == "defog": continue
    S = [eq(c, sd)[0] for sd in SEEDS]; M = {k: np.mean([s[k] for s in S], axis=0) for k in S[0]}
    pool["H/A"][0].append(M["H"][0]); pool["H/A"][1].append(M["A"][0]); pool["HGB-D/D*"][0].append(M["HGB-D"][0]); pool["HGB-D/D*"][1].append(M["D*"][0])
rng = np.random.default_rng(2026); out = []
for lab, (x, o) in pool.items():
    x, o = np.concatenate(x), np.concatenate(o); n = len(x); B = [rng.integers(0, n, n) for _ in range(2000)]
    r = bca(lambda b: x[b].sum() / max(o[b].sum(), 1e-9), B, n); out.append({"quantity": lab, "scope": "5 cohorts without defog", "participants": n, "est": r[0], "bca_lo": r[1], "bca_hi": r[2]})
print(pd.DataFrame(out).round(3).to_string(index=False)); pd.DataFrame(out).to_csv(os.path.join(OUTR, "learner_without_defog.csv"), index=False)
