import os, sys, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_newref_val as nv
from devcheck_newref import *
from devcheck_ctl import Parallel, delayed
LV = (0.05, 0.10, 0.20, 0.40); G = ("random", "timing", "task", "detector"); K = {}


def gen(C, g, f, r):
    ev = C.ev
    if g == "random":
        return m3.markov(ev.n, r, f)
    if g == "detector":
        x = np.zeros(ev.n, bool); d = C.detect(np.random.default_rng(5), x, "fast", "none").mean(); return C.detect(r, m3.markov(ev.n, r, max(f - d * 0.5, 0.01)), "fast", "none") if d < f else C.detect(r, x, "fast", "none") & (r.random(int(ev.sid.max()) + 1) < f / d)[ev.sid]
    if g == "timing":
        h = C.hz
    else:
        e = pd.factorize(C.el)[0]; on = np.bincount(e[ev.es], minlength=e.max() + 1); h = ((on + 0.5) / np.bincount(e))[e]
    if (C.c, g, f) not in K:
        lo, hi, q = 1e-4, 500.0, np.random.default_rng(777)
        for _ in range(25):
            a = np.sqrt(lo * hi); s = np.flatnonzero(q.random(ev.n) < np.minimum(1, a * h)); m = C.spans(s, q.geometric(1 / 6.0, len(s))).mean(); lo, hi = (a, hi) if m < f else (lo, a)
        K[C.c, g, f] = a
    s = np.flatnonzero(r.random(ev.n) < np.minimum(1, K[C.c, g, f] * h)); return C.spans(s, r.geometric(1 / 6.0, len(s)))


def job(c, a, b):
    nv.VARS = ("D3",)
    if c not in nv.CACHE:
        nv.CACHE[c] = nv.Cohort(c)
    C = nv.CACHE[c]; out = []
    for i, g in enumerate(G):
        for f in LV:
            for rep in range(a, b):
                r = np.random.default_rng([20261224, COH8.index(c), i, int(100 * f), rep]); q = gen(C, g, f, r); s = C.P["D3"].score(q); ok = C.P["D3"].ok; out.append({"cohort": c, "generator": g, "level": f, "rep": rep, "on": q.mean(), "episodes": len(ok), **{f"{u}|obs": s[u][0].sum() for u in RULES}, **{f"{u}|null": np.where(ok, s[u][1], s[u][0]).sum() for u in RULES}})
    return out


if __name__ == "__main__":
    n, step = int(AR[0]), 10; cs = [c for c in COH8 if c != "twente"]; t = time.time(); R = pd.DataFrame([x for o in Parallel(n_jobs=int(AR[1]))(delayed(job)(c, a, a + step) for c in cs for a in range(0, n, step)) for x in o]); R.to_csv("results_devcheck/v20/validation_levels.csv", index=False); print(f"{time.time() - t:.0f} s")
    F = R[~R.cohort.isin(["stanford", "abc"])]; T = []
    for (g, f), q in F.groupby(["generator", "level"], sort=False):
        e = q.drop_duplicates("cohort").episodes.sum(); T.append({"generator": g, "level": f, "cue-on": q.on.mean(), **{u: 100 * (q[f"{u}|obs"].sum() - q[f"{u}|null"].sum()) / (e * n) for u in RULES}, **{u + " obs": 100 * q[f"{u}|obs"].sum() / (e * n) for u in RULES[2:]}})
    T = pd.DataFrame(T); T.to_csv("results_devcheck/v20/validation_levels_summary.csv", index=False); print(T.round(2).to_string(index=False)); B = R.assign(**{u: 100 * (R[f"{u}|obs"] - R[f"{u}|null"]) / R.episodes for u in RULES}).groupby(["cohort", "generator", "level"])[list(RULES)].mean(); print("largest bias in one cohort", B.abs().max().round(2).to_dict()); print(B.abs().stack().sort_values(ascending=False).head(12).round(2).to_string())
