import os, sys
MODE = sys.argv[1]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import devcheck_inflation as di
import devcheck_inflation5 as d5
import devcheck_bca as bc
import devcheck_chancecorr as cc
from devcheck_ctl import D_, H_

OUTR, NEW = dr.OUTR, list(dr.NEW)
CASC = ["tdcsfog", "defog", "daphnet"]
LAB = {"conventional": ("own", True, "timely_raw", None), "no restart rule": ("own", False, "timely_raw", None), "merged": ("own", False, "timely_lead1", None),
       "matched FD": ("fd", False, "timely_lead1", None), "chance subtracted": ("fd", False, "timely_lead1", "null_lead1")}
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)


def terms(per, cl, st):
    w, cap, q, nq = LAB[st]
    if any(per[c][w] is None for c in cl):
        return None
    g = lambda n: np.concatenate([per[c][w][di.CAP(n) if cap else n][q] - (per[c][w][n][nq] if nq else 0) for c in cl])
    return g(H_), g(D_)


def boot(num, E, seed=2026):
    rng = np.random.default_rng(seed); n = len(E); B = [rng.integers(0, n, n) for _ in range(2000)]
    r = bc.bca(lambda b: 100 * num[b].sum() / E[b].sum(), B, n)
    return r[0], r[3], r[4]


def perall():
    di.REF = tuple(CASC + ["multimodal", "fogstar"] + NEW)
    return d5.per_cohort()[0]


def cascade():
    per = perall(); rows = []
    sets = [("original three (main cascade)", CASC)] + [(c, [c]) for c in CASC + ["multimodal", "fogstar"]] + [(c, [c]) for c in NEW] + [("stanford+abc", NEW)]
    for lab, cl in sets:
        E = np.concatenate([per[c]["ep"] for c in cl]); val = {}
        for st in LAB:
            t = terms(per, cl, st)
            if t is None:
                continue
            val[st] = t[0] - t[1]; r = boot(val[st], E); h, d = (100 * x.sum() / E.sum() for x in t)
            rows.append({"set": lab, "stage": st, "H": h, "D*": d, "H - D*": r[0], "lo": r[1], "hi": r[2], "episodes": int(E.sum())})
        r = boot(val["conventional"] - val["merged"], E)
        rows.append({"set": lab, "stage": "change, conventional minus merged", "H - D*": r[0], "lo": r[1], "hi": r[2], "episodes": int(E.sum())})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTR, "check_h_minus_d_by_stage.csv"), index=False); print(R.round(2).to_string(index=False))


def loo():
    per = perall(); rows = []
    E = np.concatenate([per[c]["ep"] for c in NEW]); who = [(c, i) for c in NEW for i in range(len(per[c]["ep"]))]
    T = {st: terms(per, NEW, st) for st in ("conventional", "no restart rule", "merged")}
    for k in [None] + list(np.flatnonzero(E > 0)):
        m = np.ones(len(E), bool)
        if k is not None:
            m[k] = False
        r = {"left out": "none" if k is None else f"{who[k][0]} #{who[k][1] + 1}", "episodes left out": 0 if k is None else int(E[k])}
        for st, (h, d) in T.items():
            r[f"H {st}"], r[f"D* {st}"] = 100 * h[m].sum() / E[m].sum(), 100 * d[m].sum() / E[m].sum()
            e, lo, hi = boot((h - d)[m], E[m]); r[f"H-D* {st}"], r[f"lo {st}"], r[f"hi {st}"] = e, lo, hi
        e, lo, hi = boot((T["conventional"][0] - T["conventional"][1] - T["merged"][0] + T["merged"][1])[m], E[m]); r["change"], r["change lo"], r["change hi"] = e, lo, hi
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTR, "check_leave_one_participant_out.csv"), index=False)
    print(R.head(1).T.round(2).to_string()); L = R.iloc[1:]
    print(pd.DataFrame({"min": L.min(numeric_only=True), "max": L.max(numeric_only=True)}).round(2).to_string())
    print("H-D* conventional lower limit above 0 in", int((L["lo conventional"] > 0).sum()), "of", len(L), "; merged interval includes 0 in", int(((L["lo merged"] < 0) & (L["hi merged"] > 0)).sum()), "; change lower limit above 0 in", int((L["change lo"] > 0).sum()))
    print(R.sort_values("episodes left out", ascending=False).head(9)[["left out", "episodes left out", "H conventional", "H merged", "H-D* conventional", "lo conventional", "H-D* merged"]].round(2).to_string(index=False))


def seven():
    cl7 = ["tdcsfog", "daphnet", "multimodal", "defog", "fogstar"] + NEW; rows = []
    sets = [("seven cohorts", cl7)] + [(f"seven without {c}", [x for x in cl7 if x != c]) for c in cl7] + [("original five", cl7[:5]), ("stanford+abc", NEW)] + [(c, [c]) for c in cl7]
    for lab, cl in sets:
        T, _ = cc.terms(tuple(cl), "mean"); ep = T["ep"] / 100
        for s in ("H", "D*", "HGB-D", "A"):
            e, lo, hi, p = cc.ci(T[s + "obs"] - T[s + "null"], ep)
            rows.append({"set": lab, "controller": s, "above chance": e, "lo": lo, "hi": hi, "p": p, "timely_%": 100 * T[s + "obs"].sum() / T["ep"].sum(), "chance_%": 100 * T[s + "null"].sum() / T["ep"].sum(),
                         "participants": len(ep), "episodes": int(T["ep"].sum())})
    T1, _ = cc.terms(tuple(cl7[:5]), "mean"); T2, _ = cc.terms(tuple(NEW), "mean")
    v = lambda T, b: 100 * (T["Hobs"] - T["Hnull"])[b].sum() / T["ep"][b].sum()
    rng = np.random.default_rng(2026); n1, n2 = len(T1["ep"]), len(T2["ep"]); D = [v(T1, rng.integers(0, n1, n1)) - v(T2, rng.integers(0, n2, n2)) for _ in range(10000)]
    print("original five minus new two, H above chance", round(v(T1, slice(None)) - v(T2, slice(None)), 2), np.percentile(D, [2.5, 97.5]).round(2))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTR, "check_seven_cohorts_equal_cueon.csv"), index=False); print(R[R.controller.isin(["H", "A"])].round(2).to_string(index=False))


def full():
    per = perall(); rows = []
    for lab, cl in (("original three", CASC), ("abc", ["abc"])):
        E = np.concatenate([per[c]["ep"] for c in cl]); v = {st: terms(per, cl, st) for st in LAB}; d = {st: h - x for st, (h, x) in v.items()}
        for a, b in (("conventional", "merged"), ("conventional", "chance subtracted"), ("merged", "matched FD"), ("matched FD", "chance subtracted")):
            r = boot(d[a] - d[b], E); rows.append({"set": lab, "decrease": f"{a} minus {b}", "from": 100 * d[a].sum() / E.sum(), "to": 100 * d[b].sum() / E.sum(), "est": r[0], "lo": r[1], "hi": r[2]})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTR, "check_full_decrease.csv"), index=False); print(R.round(2).to_string(index=False))


{"cascade": cascade, "loo": loo, "seven": seven, "full": full}[MODE]()
