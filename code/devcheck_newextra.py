import os, sys, json, re
MODE = sys.argv[1]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import devcheck_bca as bc
import mx_burden as mb, mx5_anticipation as mx5
NEW = os.path.join("results_devcheck", "newref"); TAB = os.path.join(NEW, "tables"); S = (42, 1, 2, 3, 4); N = {v: k for k, v in json.load(open(os.path.join(NEW, "names.json"))).items()}
LAB4 = ("twente", "tdcsfog", "daphnet", "multimodal"); SIX = LAB4 + ("defog", "fogstar"); TWO = ("stanford", "abc"); EIGHT = SIX + TWO; LAB3 = LAB4[1:]; FIVE = SIX[1:]; SEVEN = EIGHT[1:]
SETS = {"four laboratory": LAB4, "original six": SIX, "two further": TWO, "eight": EIGHT, "three laboratory": LAB3, "original five": FIVE, "seven": SEVEN, "home": ("defog",), **{c: (c,) for c in EIGHT if c != "defog"}}
W = {**{k: {k: 1} for k in ("H", "D*", "HGB-D", "A")}, "H - D*": {"H": 1, "D*": -1}, "HGB-D - D*": {"HGB-D": 1, "D*": -1}, "H - A": {"H": 1, "A": -1}, "H - HGB-D": {"H": 1, "HGB-D": -1}, "A - D*": {"A": 1, "D*": -1}, "target": {"A": .5, "H": .5, "D*": -.5, "HGB-D": -.5}, "learner": {"H": .5, "HGB-D": .5, "A": -.5, "D*": -.5}}
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
CU = {}


def cue(c, sd):
    if (c, sd) not in CU:
        CU[c, sd] = np.load(os.path.join(NEW, "cues", f"{c}_seed{sd}.npz"))
    return CU[c, sd]


def idx(c, sd=42):
    z = np.load(os.path.join(NEW, "twente", "chancecorr", f"{c}_seed{sd}.npz") if c == "twente" else os.path.join("results_devcheck", "chancecorr", f"{c}_seed{sd}.npz"), allow_pickle=True); return z["esi"], len(z["hours"]), z


def boot(num, den, m=100, seed=2026):
    k = den > 0; num, den = num[k], den[k]; n = len(den); rng = np.random.default_rng(seed); B = [rng.integers(0, n, n) for _ in range(2000)]; r = bc.bca(lambda b: m * num[b].sum() / max(den[b].sum(), 1e-9), B, n); return r[0], r[3], r[4]


f = lambda r: f"{r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}]"


def pub():
    T = {}
    for c in EIGHT:
        e, ns, _ = idx(c); T[c, "ep"] = np.bincount(e, minlength=ns).astype(float)
        for s, n in N.items():
            for u in ("timely", "single runs", "three_windows_6s", "single_window_2s"):
                for w in ("obs", "null"):
                    T[c, s, u, w] = np.mean([np.bincount(e, weights=cue(c, sd)[f"{n}|burden|primary|{u}|{w}"].astype(float), minlength=ns) for sd in S], axis=0)
    R = []
    for u in ("three_windows_6s", "single_window_2s", "single runs", "timely"):
        for l, cl in SETS.items():
            E = np.concatenate([T[c, "ep"] for c in cl])
            for k, w in W.items():
                o, z = (np.concatenate([sum(v * T[c, s, u, q] for s, v in w.items()) for c in cl]) for q in ("obs", "null")); a, d = boot(o, E), boot(o - z, E); R.append({"rule": u, "set": l, "quantity": k, "credited": f(a), "chance": round(100 * z.sum() / E.sum(), 1), "difference": f(d), "chance share of credited %": round(100 * z.sum() / o.sum(), 0) if k in N else np.nan, "est": d[0], "lo": d[1], "hi": d[2]})
    R = pd.DataFrame(R); R.to_csv(os.path.join(TAB, "published_rules_all_sets.csv"), index=False); q = R[~R["set"].isin(["three laboratory"])]; print(q[q.quantity.isin(["H", "D*", "HGB-D", "A", "H - HGB-D", "target", "learner"]) & q["set"].isin(["four laboratory", "original six", "two further", "eight", "home", "twente"])].drop(columns=["est", "lo", "hi"]).to_string(index=False))
    P = R[R.quantity.isin(list(N))]; print("smallest chance share of credited", P[P["set"].isin(["original six", "eight", "two further", "home", "original five", "seven"])].groupby(["rule", "set"], sort=False)["chance share of credited %"].agg(["min", "max"]).to_string())
    for u in ("three_windows_6s", "single_window_2s"):
        a = {c: max(N, key=lambda s: T[c, s, u, "obs"].sum()) for c in EIGHT}; b = {c: max(N, key=lambda s: (T[c, s, u, "obs"] - T[c, s, u, "null"]).sum()) for c in EIGHT}; print(u, "selected by credited share", a, "\n  by share above chance", b)


def cascade():
    sys.argv = ["x", "none"]; import devcheck_cascade3 as k3, devcheck_inflation as di
    rd = pd.read_csv; ix = {c: idx(c)[:2] for c in EIGHT}
    def read(p, *a, **k):
        q = str(p).replace("\\", "/"); m = re.search(r"controllers/([a-z]+)/seed(\d+)/terms_inflation\.csv$", q)
        if not m:
            return rd(p, *a, **k)
        c, sd = m.group(1), int(m.group(2))
        if c == "twente":
            return rd(os.path.join(NEW, "twente", "terms", f"seed{sd}.csv"))
        T = rd(p, *a, **k); T = T[~T.controller.str.contains("capped")].copy(); z = cue(c, sd); e, ns = ix[c]
        for (n, v, key), g in T.groupby(["controller", "variant", "key"], sort=False):
            for u, col, nul in (("timely", "timely_lead1", "null_lead1"), ("single runs", "timely_raw", "null_raw")):
                assert np.allclose(g[col], np.bincount(e, weights=z[f"{n}|{v}|{key}|{u}|obs"].astype(float), minlength=ns), atol=1e-4); T.loc[g.index, nul] = np.bincount(e, weights=z[f"{n}|{v}|{key}|{u}|null"].astype(float), minlength=ns)
        return T
    pd.read_csv = read; k3.COH = EIGHT; per, use, mixed, sup = k3.load(); print("enter", use, "mixed", mixed); print(sup[sup.cohort == "twente"].round(1).to_string(index=False)); R, H = [], []
    sets = {k: v for k, v in SETS.items() if k in ("four laboratory", "original six", "two further", "eight", "home", "twente", "original five")}; sets.update({f"six without {c}": tuple(x for x in SIX if x != c) for c in SIX})
    for l, cl in sets.items():
        E = np.concatenate([per[c]["ep"] for c in cl])
        for k in ("H", "D*", "HGB-D", "A", "H - D*", "H - HGB-D", "target"):
            v = {st: sum(w * k3.term(per, cl, s, a, q, nq) for s, w in W[k].items()) for st, a, q, nq in k3.STAGES}; v["decrease"] = v["single cue runs"] - v["chance subtracted"]
            R += [{"set": l, "quantity": k, "stage": st, "v": f(boot(x, E))} for st, x in v.items()]
        if not l.startswith("six w"):
            H += [{"set": l, **r} for k in ("H", "H - D*") for r in k3.shapley(per, cl, k)]
    R = pd.DataFrame(R); R.to_csv(os.path.join(TAB, "cascade_all_sets.csv"), index=False); print(R.set_index(["quantity", "set", "stage"]).v.unstack()[[s[0] for s in k3.STAGES] + ["decrease"]].to_string()); H = pd.DataFrame(H); H.to_csv(os.path.join(TAB, "shapley_all_sets.csv"), index=False); print(H.round(1).to_string(index=False))


def target():
    P = {}
    for c in EIGHT:
        Z = [np.load(os.path.join(NEW, "twente", "patient_units", f"{c}_seed{sd}.npz") if c == "twente" else os.path.join("results_devcheck", "patient_units", f"{c}_seed{sd}.npz")) for sd in S]; P[c] = {k: np.mean([z[k] for z in Z], axis=0) for k in Z[0].files}
    R = []
    for l, cl in SETS.items():
        for k in ("H - HGB-D", "A - D*", "target", "HGB-D - D*", "H - A", "learner"):
            g = lambda q: np.concatenate([sum(v * P[c][f"equal|{s}|{q}"] for s, v in W[k].items()) for c in cl]); h, fo = (np.concatenate([P[c][q] for c in cl]) for q in ("hours", "fog")); R.append({"set": l, "contrast": k, "unnecessary cues/h": f(boot(g("fd"), h, 1)), "FoG time pp": f(boot(g("fogon"), fo))})
        for a, b in (("HGB-D", "D*"), ("H", "A"), ("H", "HGB-D")):
            x, y, h = (np.concatenate([P[c][q] for c in cl]) for q in (f"equal|{a}|fd", f"equal|{b}|fd", "hours")); n = len(h); rng = np.random.default_rng(2026); B = [rng.integers(0, n, n) for _ in range(2000)]; r = bc.bca(lambda i: x[i].sum() / max(y[i].sum(), 1e-9), B, n); R.append({"set": l, "contrast": f"ratio of false deliveries {a}/{b}", "unnecessary cues/h": f"{r[0]:.2f} [{r[3]:.2f}, {r[4]:.2f}]"})
    R = pd.DataFrame(R); R.to_csv(os.path.join(TAB, "target_cost_all_sets.csv"), index=False); print(R[~R["set"].isin(["daphnet", "multimodal", "fogstar", "stanford", "abc", "tdcsfog"])].fillna("").to_string(index=False))


def shift():
    import devcheck_newvalues as nv
    from joblib import Parallel, delayed
    Parallel(n_jobs=3)([delayed(nv.shifts)("twente", d) for d in (-2, -1, 0, 1, 2)] + [delayed(nv.gaps)("twente")]); ix = {c: idx(c)[:2] for c in EIGHT}; R = []
    for kind, keys in (("shift", (-2, -1, 0, 1, 2)), ("gap", ("1 s", "2 s", "3 s"))):
        for key in keys:
            Z = {c: np.load(os.path.join(NEW, "shift", f"{c}_d{key}.npz") if kind == "shift" else os.path.join(NEW, "gap", f"{c}.npz")) for c in EIGHT}
            for l in ("three laboratory", "four laboratory", "original six", "eight"):
                cl = SETS[l]; E = np.concatenate([np.bincount(ix[c][0], minlength=ix[c][1]) for c in cl]).astype(float); m = E > 0
                for k in ("H", "D*", "HGB-D - D*", "H - A", "H - HGB-D", "H - D*", "target", "learner"):
                    g = lambda c, w: np.mean([np.bincount(ix[c][0], weights=sum(v * Z[c][f"{sd}|{s}|{w}" if kind == "shift" else f"{sd}|{s}|{key}|{w}"] for s, v in W[k].items()), minlength=ix[c][1]) for sd in S], axis=0)
                    d = np.concatenate([g(c, "obs") - g(c, "null") for c in cl]); r = mb.invert(d[m], E[m] / 100, mc=20000); R.append({"kind": kind, "at": key if kind == "gap" else key / 2, "set": l, "quantity": k, "v": f((r[0], r[3], r[4])), "est": r[0], "lo": r[3], "hi": r[4], "p": r[2]})
    R = pd.DataFrame(R); R.to_csv(os.path.join(TAB, "shift_gap_all_sets.csv"), index=False)
    for kind, g in R.groupby("kind", sort=False):
        print(g.set_index(["set", "quantity", "at"]).v.unstack().to_string())


def misc():
    from devcheck_neweq import cell, Z as ZE
    rows = []
    for k in ("H", "D*", "HGB-D", "A"):
        p = np.array([cell((c,), {k: 1}, "equal", "null")[3] for c in EIGHT]); o = np.argsort(p); a = np.empty(8); a[o] = np.minimum(1, np.maximum.accumulate((8 - np.arange(8)) * p[o])); rows += [{"controller": k, "cohort": c, "p": x, "Holm": y} for c, x, y in zip(EIGHT, p, a)]
    H = pd.DataFrame(rows); H.to_csv(os.path.join(TAB, "holm_cohorts.csv"), index=False); print(H.set_index(["controller", "cohort"])[["p", "Holm"]].unstack(0).round(4).to_string())
    from scipy.stats import norm
    for l in ("three laboratory", "four laboratory", "original six"):
        cl = SETS[l]; ep = np.concatenate([ZE[c]["ep"] for c in cl]); m = ep > 0; g = lambda s: np.concatenate([ZE[c][f"equal|{s}|obs"] - ZE[c][f"equal|{s}|null"] for c in cl])
        for k in ("H - D*", "H - HGB-D", "target"):
            d = sum(v * g(s) for s, v in W[k].items())[m]; e = ep[m]; n = len(e); th = d.sum() / e.sum(); se = np.sqrt(n / (n - 1) * ((d - th * e) ** 2).sum()) / e.sum(); print(l, k, "estimate", round(100 * th, 2), "se", round(100 * se, 2), {f"{x} points, {int(100 * pw)}%": int(np.ceil((norm.ppf(.975) + norm.ppf(pw)) ** 2 * se ** 2 * n / (x / 100) ** 2)) for x in (2.0, 2.4, 3.0, round(abs(100 * th), 2)) for pw in (.8, .9)})
    for c in ("tdcsfog", "fogstar", "defog"):
        e, ns, z = idx(c); ft = z["ftype"].astype(str); q = lambda s, w: np.mean([sum(a * cue(c, sd)[f"{N[s]}|burden|{k}|timely|{w}"].astype(float) for k, a in zip(cue(c, sd)[f"{N[s]}|mix|eq|keys"], cue(c, sd)[f"{N[s]}|mix|eq|w"])) for sd in S], axis=0)
        for t in dict.fromkeys(ft):
            m = ft == t; E = np.bincount(e[m], minlength=ns).astype(float); j = E > 0; o = []
            for k in ("H", "D*", "HGB-D", "A", "H - D*", "H - HGB-D", "HGB-D - D*"):
                d = np.bincount(e[m], weights=sum(v * (q(s, "obs") - q(s, "null")) for s, v in W[k].items())[m], minlength=ns); r = mb.invert(d[j], E[j] / 100, mc=20000); o.append(f"{k} {r[0]:+.1f} [{r[3]:.1f}, {r[4]:.1f}] p{r[2]:.3f}")
            print(c, t, int(m.sum()), "episodes", int(j.sum()), "participants |", " | ".join(o))


{"pub": pub, "cascade": cascade, "target": target, "shift": shift, "misc": misc}[MODE]()
