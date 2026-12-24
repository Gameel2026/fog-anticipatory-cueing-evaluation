import os, sys, itertools, math
MODE = sys.argv[1]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import devcheck_inflation as di
import devcheck_inflation5 as d5
import devcheck_bca as bc
from devcheck_ctl import D_, HD, H_, A_, OUTC

COH = ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc"); ORIG = COH[:5]; NEW = COH[5:]
OUT = os.path.join("results_devcheck", "cascade3"); os.makedirs(OUT, exist_ok=True)
INV = {v: k for k, v in di.CTL.items()}; CHOICES = ("merged deliveries", "matched false deliveries", "chance reference")
STAGES = [("single cue runs", "own", "timely_raw", None), ("merged deliveries", "own", "timely_lead1", None), ("matched false deliveries", "fd", "timely_lead1", None), ("chance subtracted", "fd", "timely_lead1", "null_lead1")]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 30)


def load(names=None):
    di.REF = COH; d5.NAMES = list(names or di.CTL)
    return d5.per_cohort()


def term(per, cl, s, where, q, nq):
    g = lambda x: np.concatenate([per[c][where][INV[s]][x] for c in cl])
    return g(q) - (g(nq) if nq else 0)


def boot(num, E, seed=2026):
    n = len(E); rng = np.random.default_rng(seed); B = [rng.integers(0, n, n) for _ in range(2000)]
    r = bc.bca(lambda b: 100 * num[b].sum() / max(E[b].sum(), 1), B, n)
    return r[0], r[3], r[4]


def support():
    a = load()[3]; b = load(list(di.CTL) + [di.CAP(n) for n in di.CTL])[3]
    a["enters with capped curves"] = b["enters"]; a.to_csv(os.path.join(OUT, "support_by_seed.csv"), index=False); print(a.round(1).to_string(index=False))
    print(a.groupby("cohort", sort=False)[["enters", "enters with capped curves"]].agg(["sum", "all"]).to_string())


def shapley(per, cl, which):
    E = np.concatenate([per[c]["ep"] for c in cl])
    def v(S):
        q, nq = ("timely_lead1", "null_lead1") if CHOICES[0] in S else ("timely_raw", "null_raw"); w = "fd" if CHOICES[1] in S else "own"; nq = nq if CHOICES[2] in S else None
        t = lambda s: term(per, cl, s, w, q, nq).sum()
        return 100 * (t("H") - t("D*") if which == "H - D*" else t(which)) / E.sum()
    V = {S: v(S) for r in range(4) for S in itertools.combinations(CHOICES, r)}; rows = []
    for i in CHOICES:
        o = [x for x in CHOICES if x != i]; phi = sum(math.factorial(r) * math.factorial(2 - r) / 6 * (V[S] - V[tuple(x for x in CHOICES if x in S or x == i)]) for r in range(3) for S in itertools.combinations(o, r))
        rows.append({"quantity": which, "choice": i, "pp": phi, "share_%": 100 * phi / (V[()] - V[CHOICES]), "from": V[()], "to": V[CHOICES]})
    return rows


def cascade():
    per, use, mixed, _ = load(); print("enter in every seed:", use, "; mixed:", mixed)
    oo, nn = [c for c in ORIG if c in use], [c for c in NEW if c in use]
    sets = [("original, all that enter", oo), ("original five, to merged", list(ORIG)), ("two further, to merged", list(NEW))] + ([("two further, that enter", nn)] if nn else []) + [(c, [c]) for c in COH]
    R, D, S = [], [], []
    for lab, cl in sets:
        E = np.concatenate([per[c]["ep"] for c in cl]); ok = all(c in use for c in cl); val = {}
        for st, w, q, nq in STAGES:
            if w == "fd" and not ok:
                continue
            T = {s: term(per, cl, s, w, q, nq) for s in INV}; T["H - D*"] = T["H"] - T["D*"]; T["H - HGB-D"] = T["H"] - T["HGB-D"]; T["HGB-D - D*"] = T["HGB-D"] - T["D*"]; val[st] = T
            for k, x in T.items():
                e, lo, hi = boot(x, E); R.append({"set": lab, "stage": st, "quantity": k, "est": e, "lo": lo, "hi": hi, "participants with episodes": int((E > 0).sum()), "episodes": int(E.sum()), "cohorts": " ".join(cl)})
        ends = [("single cue runs", "merged deliveries")] + ([("single cue runs", "chance subtracted"), ("merged deliveries", "matched false deliveries"), ("matched false deliveries", "chance subtracted")] if ok else [])
        for a, b in ends:
            for k in ("H", "H - D*"):
                e, lo, hi = boot(val[a][k] - val[b][k], E); D.append({"set": lab, "decrease": f"{a} to {b}", "quantity": k, "est": e, "lo": lo, "hi": hi})
        if ok:
            S += [{"set": lab, **r} for k in ("H", "H - D*", "D*", "HGB-D", "A") for r in shapley(per, cl, k)]
    R, D, S = pd.DataFrame(R), pd.DataFrame(D), pd.DataFrame(S)
    R.to_csv(os.path.join(OUT, "cascade.csv"), index=False); D.to_csv(os.path.join(OUT, "decrease.csv"), index=False); S.to_csv(os.path.join(OUT, "shapley.csv"), index=False)
    R["v"] = [f"{e:.1f} [{l:.1f}, {h:.1f}]" for e, l, h in zip(R.est, R.lo, R.hi)]
    print(R.pivot_table(index=["set", "stage"], columns="quantity", values="v", aggfunc="first", sort=False).to_string() if False else R.set_index(["set", "stage", "quantity"]).v.unstack().loc[[s for s, _ in sets]].to_string())
    print(D.round(2).to_string(index=False)); print(S[S.quantity.isin(["H", "H - D*"])].round(1).to_string(index=False))


if MODE != "none":
    {"support": support, "cascade": cascade}[MODE]()
