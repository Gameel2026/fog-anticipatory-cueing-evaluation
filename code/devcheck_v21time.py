import os, sys, pickle
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_refit as rf
import mx_burden as mb
from devcheck_ctl import cohort_meta, full_ev, Parallel, delayed
from devcheck_v20score import CUES, CTL, points
from devcheck_v19lib import SETS, W, S, EQ
from scipy.stats import norm
OUT = os.path.join("results_devcheck", "v21"); PTS = ("eq", "own", "target10", "0.05", "0.10", "0.20", "0.30", "0.40"); COH = ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc")
COL = ("fd", "len", "lenon", "out", "outfog", "fogon", "on", "merged")


def lengths(ev, q, si, ns):
    c = ev.deliveries(q, mb.GAP_W); rs = c & ~(np.r_[False, c[:-1]] & ~ev.first); m = int(rs.sum()); bc = lambda w: np.bincount(si, weights=np.asarray(w, float), minlength=ns); fog = ev.fog.astype(bool); z = ev.zone.astype(bool)
    if m == 0:
        return np.zeros((ns, len(COL)))
    r = np.cumsum(rs) * c; k = lambda w: np.bincount(r[c], weights=w[c].astype(float), minlength=m + 1)[1:]; bad = k(z) == 0; s = si[rs]; p = lambda w: np.bincount(s, weights=w * bad, minlength=ns)
    return np.column_stack([p(np.ones(m)), p(k(c)), p(k(q)), bc(q & ~z), bc(q & ~fog), bc(q & fog), bc(q), bc(c & ~z)])


def one(c, sd):
    ev = full_ev(cohort_meta(c)); si, _, ns = mb._index(ev); Q = {k: np.unpackbits(b, count=n).astype(bool) for k, (b, n) in pickle.load(open(os.path.join(CUES, f"{c}_seed{sd}.pkl"), "rb")).items() if k[1] == "main"}; P = points(Q, rf.cstar(c, sd)); M = {}; o = {}
    for n in CTL:
        for p in PTS:
            mix = [((n, "main", "0.10"), 1.0)] if p == "target10" else P[n, "main", p][0]; v = 0
            for k, w in mix:
                if w:
                    if k not in M:
                        M[k] = lengths(ev, Q[k], si, ns)
                    v = v + w * M[k]
            o[n, p] = v
    b = np.load(os.path.join("results_devcheck", "v20", "parts", f"{c}_seed{sd}.npz")); d = max(max(np.abs(o[n, p][:, 0] - b[f"{n}|main|{p}|burden"][:, 0]).max(), np.abs(o[n, p][:, 5] - b[f"{n}|main|{p}|burden"][:, 1]).max(), np.abs(o[n, p][:, 6] - b[f"{n}|main|{p}|burden"][:, 2]).max()) for n in CTL for p in PTS if p != "target10")
    return c, sd, o, np.bincount(si, minlength=ns).astype(float), np.bincount(si, weights=ev.fog.astype(float), minlength=ns), np.bincount(si, weights=(~ev.zone.astype(bool)).astype(float), minlength=ns), d


def ci(f, B, n):
    v = np.array([f(b) for b in B]); e = f(np.arange(n)); j = np.array([f(np.delete(np.arange(n), i)) for i in range(n)]); z0 = norm.ppf(np.clip((v < e).mean() + .5 * (v == e).mean(), 1e-6, 1 - 1e-6)); d = j.mean() - j; a = (d ** 3).sum() / (6 * (d ** 2).sum() ** 1.5) if (d ** 2).sum() > 0 else 0; q = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in norm.ppf([.025, .975])]; return e, np.quantile(v, q[0]), np.quantile(v, q[1])


def summary(D, sets):
    R = []
    for l in sets:
        cl = [c for c in SETS[l]]; g = lambda i: np.concatenate([D[c][i] for c in cl]); w, fo = g("w"), g("fog"); n = len(w); rng = np.random.default_rng(2026); co = np.repeat(np.arange(len(cl)), [len(D[c]["w"]) for c in cl]); ix = [np.flatnonzero(co == i) for i in range(len(cl))]; B = [np.concatenate([rng.choice(j, len(j)) for j in ix]) for _ in range(2000)] if EQ else [rng.integers(0, n, n) for _ in range(2000)]
        for p in PTS:
            for q in list(CTL) + ["H - HGB-D", "target", "learner"]:
                T = {s: np.concatenate([D[c][s, p] for c in cl]) for s in W[q]}; A = sum(v * T[s] for s, v in W[q].items()); h = lambda i: w[i].sum() / 7200
                F = {"unnecessary cues per hour": lambda i: A[i, 0].sum() / h(i), "minutes per hour outside zones": lambda i: A[i, 3].sum() / 120 / h(i), "minutes per hour in unnecessary cues": lambda i: A[i, 1].sum() / 120 / h(i), "minutes per hour outside FoG": lambda i: A[i, 4].sum() / 120 / h(i), "FoG time under cue": lambda i: 100 * A[i, 5].sum() / max(fo[i].sum(), 1), "cue-on time": lambda i: 100 * A[i, 6].sum() / w[i].sum(), "mean duration (s)": lambda i: sum(v * .5 * T[s][i, 1].sum() / max(T[s][i, 0].sum(), 1e-9) for s, v in W[q].items()), "mean duration, cue on (s)": lambda i: sum(v * .5 * T[s][i, 2].sum() / max(T[s][i, 0].sum(), 1e-9) for s, v in W[q].items())}
                for m, f in F.items():
                    if EQ:
                        f = (lambda f0: lambda i: np.mean([f0(i[co[i] == c]) for c in range(len(cl))]))(f)
                    e, a, b = ci(f, B, n); R.append({"set": l, "operating point": p, "quantity": q, "measure": m, "estimate": e, "lo": a, "hi": b})
    return R


if __name__ == "__main__":
    X = Parallel(n_jobs=3)(delayed(one)(c, sd) for c in ("defog", "tdcsfog", "daphnet", "multimodal", "fogstar", "stanford", "abc") for sd in S); print("largest difference from the saved participant counts", max(x[-1] for x in X)); D = {}
    for c in COH:
        g = [x for x in X if x[0] == c]; D[c] = {k: np.mean([x[2][k] for x in g], axis=0) for k in g[0][2]}; D[c].update({"w": g[0][3], "fog": g[0][4], "outside": g[0][5]})
    pickle.dump(D, open(os.path.join(OUT, "cue_time_units_%s.pkl" % ("eq" if EQ else "ep")), "wb")); L = ("five", "three", "home", "two further"); R = pd.DataFrame(sum(Parallel(n_jobs=4)(delayed(summary)(D, [l]) for l in L), [])); R.to_csv(os.path.join(OUT, "cue_time.csv"), index=False)
    R["v"] = [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(R.estimate, R.lo, R.hi)]; pd.set_option("display.width", 250); q = R[R.quantity.isin(["H", "HGB-D", "H - HGB-D", "target"]) & R["operating point"].isin(["eq", "target10", "0.10", "0.20"])]; print(q.pivot_table(index=["operating point", "measure", "quantity"], columns="set", values="v", aggfunc="first").to_string())
