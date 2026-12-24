import os, sys, pickle, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import roc_auc_score
import devcheck_pardoel as dp
import devcheck_pardoel_ref as pr
from devcheck_ctl import Parallel, delayed
from devcheck_v19lib import Pool, SETS, f1, W as _W
import devcheck_v19lib as lib
OUT = dp.OUT if hasattr(dp, "OUT") else os.path.join("results_devcheck", "pardoel"); PT = os.path.join(OUT, "parts"); COH = pr.COH


class Fit:
    def __init__(self, c):
        R = self.R = pr.Ref(pr.Steps(c)); S = self.S = R.S; self.who = np.unique(S.ep_subj, return_inverse=True); ids = np.unique(S.subj); self.ids = ids; self.ns = ns = len(ids); si = np.searchsorted(ids, S.subj); self.si = si; self.e = np.searchsorted(ids, S.ep_subj); X, pen, u = R.X, R.pen, R.u; loc = np.zeros(X.shape[1], bool); loc[R.k1:R.k1 + R.nl] = True; Xc, Z, pc, pz = X[:, ~loc].tocsr(), X[:, loc].tocsr(), pen[~loc], pen[loc]
        P = R.P; o = np.argsort(si[P], kind="stable"); self.o = o; P = P[o]; g = si[P]; m = len(pc); self.pc = pc; D = sp.diags((R.tier >= 0).astype(float)) @ (X[S.es] - R.W @ X[u]).tocsr(); Dc, Dz = np.asarray(D[:, ~loc].todense()), D[:, loc].tocsr(); self.lim = np.searchsorted(g, np.arange(ns + 1)); self.T = np.zeros((m, len(P))); self.A = np.zeros((ns, m, m)); V = sp.lil_matrix((len(S.es), len(P))); self.h = np.zeros((len(S.es), m)); V = []
        for s in range(ns):
            a, b = self.lim[s], self.lim[s + 1]; k = np.flatnonzero(self.e == s)
            if a == b:
                continue
            w = P[a:b]; c_ = np.unique(Z[w].indices); z, x = np.asarray(Z[w][:, c_].todense()), np.asarray(Xc[w].todense()); L = np.linalg.solve(z.T @ z + np.diag(pz[c_]), z.T); r = x - z @ (L @ x); self.T[:, a:b] = r.T; self.A[s] = x.T @ r
            if len(k):
                dz = np.asarray(Dz[k][:, c_].todense()); q = dz @ L; V.append((np.repeat(k, b - a), np.tile(np.arange(a, b), len(k)), q.ravel())); self.h[k] = Dc[k] - dz @ (L @ x)
        i, j, v = map(np.concatenate, zip(*V)); self.V = sp.csr_matrix((v, (i, j)), shape=(len(S.es), len(P))); self.G = sp.csr_matrix((np.ones(len(self.e)), (self.e, np.arange(len(self.e)))), shape=(ns, len(self.e))); self.H = np.asarray(self.G @ self.h); self.ep = np.bincount(self.e, minlength=ns).astype(float)
        n = S.n; idx = np.arange(n); on = np.zeros(n, bool); on[S.es] = True; nxt = np.minimum.accumulate(np.where(on, idx, 10 ** 9)[::-1])[::-1]; us = ~S.fog & ~S.first & ~((nxt < S.a + S.len) & (nxt - idx <= pr.AHEAD)) & (idx - S.lo > 0); self.t = np.flatnonzero(us); self.ts = si[self.t]; self.since = (idx - S.lo)[self.t]; self.a = np.minimum((idx - S.lo)[S.es], pr.ZONE)
        zone = np.zeros(n + 1, int); np.add.at(zone, np.maximum(S.lo[S.es], S.es - pr.ZONE), 1); np.add.at(zone, S.es, -1); self.zone = np.cumsum(zone)[:-1] > 0

    def general(self, trig):
        c = np.r_[0, np.cumsum(trig)]; out = np.zeros(len(self.a))
        for v in np.unique(self.a[self.a > 0]):
            m = self.since >= v; t = self.t[m]; y = (c[t] - c[t - v] > 0).astype(float); k = np.flatnonzero(self.a == v); n = np.bincount(self.ts[m], minlength=self.ns); r = np.bincount(self.ts[m], weights=y, minlength=self.ns); out[k] = np.where(n > 0, r / np.maximum(n, 1), np.nan)[self.e[k]]
        return out

    def parts(self, cue):
        R, S = self.R, self.S; t = pr.triggers(S, cue); ob = pr.credit(S, S.es, t).astype(float); y = pr.credit(S, R.u, t).astype(float); v = y[R.pos][self.o]; k = np.where(R.ok, R.W @ y + self.V @ v, ob); T = self.T * v; c = np.concatenate([np.zeros((len(T), 1)), np.cumsum(T, axis=1)], axis=1); b = (c[:, self.lim[1:]] - c[:, self.lim[:-1]]).T; m = np.where(R.ok, R.W @ y + R.B @ (R.XT @ y[R.pos]), ob); g = np.where(R.tier == -1, ob, self.general(t)); g = np.where(np.isnan(g), m, g)
        q = np.r_[0, np.cumsum(t)]; ever = (ob > 0) | (q[S.ee] - q[S.es] > 0); held = np.zeros(S.n + 1, int); j = np.flatnonzero(t); np.add.at(held, j, 1); np.add.at(held, np.minimum(j + pr.REFR, S.a[j] + S.len[j]), -1); held = np.cumsum(held)[:-1] > 0; bc = lambda x: np.bincount(self.si, weights=np.asarray(x, float), minlength=self.ns)
        return {"z": np.column_stack([self.G @ ob, self.G @ k, b]), "g": self.G @ g, "identified": self.G @ ever.astype(float), "false": bc(t & ~S.fog & ~self.zone), "on": bc(cue), "on outside": bc(cue & ~S.fog), "held": bc(held), "steps": bc(np.ones(S.n)), "outside": bc(~S.fog)}

    def const(self):
        return {"A": self.A, "H": self.H, "pc": self.pc, "ep": self.ep}


def slow_general(F, trig, k):
    S = F.S; e = S.es[k]; s = S.ep_subj[k]; a = int(F.a[k]); ons = set(S.es.tolist()); v = []
    for t in range(S.n):
        if S.subj[t] != s or S.fog[t] or S.first[t] or t - S.lo[t] < max(a, 1):
            continue
        if any(q in ons for q in range(t, min(t + pr.AHEAD, S.a[t] + S.len[t] - 1) + 1)):
            continue
        v.append(trig[t - a:t].any())
    return np.mean(v)


def check(c):
    F = Fit(c); r = np.random.default_rng(3); w = 0; d = 0
    for f in (0.15, 0.5):
        x = pr.markov(F.S.n, r, f, 8); o, m = F.R.score(x); p = F.parts(x); z = p["z"]; be = np.linalg.solve(F.A.sum(0) + np.diag(F.pc), z[:, 2:].sum(0)); w = max(w, np.abs(z[:, 1] + F.H @ be - np.bincount(F.e, weights=m, minlength=F.ns)).max()); t = pr.triggers(F.S, x); g = F.general(t); d = max(d, max(abs(g[k] - slow_general(F, t, k)) for k in r.choice(np.flatnonzero(F.a > 0), 4, replace=False)))
    print(c, "chance from the refitted parts against the reference", f"{w:.1e}", "general part against plain code", f"{d:.1e}", flush=True)


def cue_of(c, q, sd):
    pool, k, _ = dp.CONF[q]; F = [pickle.load(open(dp.path(c, pool, sd, int(s), f"n{k}"), "rb")) for s in np.unique(np.load(os.path.join(dp.DATA, f"{c}.npz"))["subj"])]; te = np.concatenate([f["te"] for f in F]); s = np.empty(len(te), np.float32); s[te] = np.concatenate([f["score"] for f in F]); assert len(np.unique(te)) == len(te); return s


def score(c):
    F = Fit(c); y = np.load(os.path.join(dp.DATA, f"{c}.npz"))["y"]; np.savez(os.path.join(PT, f"{c}_const.npz"), **F.const())
    for q, (_, _, seeds) in dp.CONF.items():
        A, M = {}, []
        for sd in seeds:
            s = cue_of(c, q, sd); x = s > 0; p = F.parts(x)
            for k, v in p.items():
                A[k] = A.get(k, 0) + v / len(seeds)
            M.append([[x[i & y].mean(), (~x[i & ~y]).mean(), roc_auc_score(y[i], s[i])] if (i & y).any() and (i & ~y).any() else [np.nan] * 3 for i in (F.S.subj == v for v in F.ids)])
        np.savez(os.path.join(PT, f"{c}_{q}.npz"), **A, windows=np.mean(M, axis=0))
    print(time.strftime("%H:%M:%S"), c, "scored", flush=True)


def tables():
    R = []; ok = np.nanmean
    for l in ("five", "five without FoG-STAR", "three", "home", "two further", "seven", "tdcsfog", "daphnet", "multimodal", "fogstar", "stanford", "abc"):
        cl = SETS[l]; P = Pool.__new__(Pool); lib.const = lambda c, tag="x": dict(np.load(os.path.join(PT, f"{c}_const.npz"))); P.__init__(cl)
        for q in dp.CONF:
            Z = [np.load(os.path.join(PT, f"{c}_{q}.npz")) for c in cl]; cat = lambda k: np.concatenate([z[k] for z in Z]); o, m = P.totals([z["z"] for z in Z]); B = P.B; g = B @ cat("g"); E = np.maximum(P.E, 1); w = cat("windows"); has = ~np.isnan(w[:, 0]); wm = lambda j: 100 * (B[:, has] @ w[has, j]) / np.maximum(B[:, has].sum(1), 1); st = B @ cat("steps")
            V = {"credited before onset": 100 * o / E, "matched": 100 * m / E, "general": 100 * g / E, "situation": 100 * (m - g) / E, "approach": 100 * (o - m) / E, "matched share": 100 * m / o, "general share": 100 * g / o, "situation share": 100 * (m - g) / o, "approach share": 100 * (o - m) / o, "identified, original definition": 100 * (B @ cat("identified")) / E, "window sensitivity": wm(0), "window specificity": wm(1), "window AUC": wm(2), "cue-on time": 100 * (B @ cat("on")) / st, "cue-on time outside FoG": 100 * (B @ cat("on outside")) / (B @ cat("outside")), "time within 2.5 s after a trigger": 100 * (B @ cat("held")) / st, "false triggers per hour": (B @ cat("false")) / (st * 0.2 / 3600)}; R.append({"set": l, "configuration": q, **{f"{k}{s}": x[i] for k, v in V.items() for x in (P.bca(v),) for i, s in enumerate(("", " lo", " hi"))}})
    return pd.DataFrame(R)


if __name__ == "__main__":
    os.makedirs(PT, exist_ok=True)
    if AR[0] == "check":
        Parallel(n_jobs=int(AR[2]))(delayed(check)(c) for c in AR[1].split(","))
    if AR[0] == "score":
        left = [(q, c, sd, s) for q, (p, k, seeds) in dp.CONF.items() for c in COH for sd in seeds for s in np.unique(np.load(os.path.join(dp.DATA, f"{c}.npz"))["subj"]) if not os.path.exists(dp.path(c, p, sd, int(s), f"n{k}"))]
        if left:
            sys.exit(f"{len(left)} folds are not finished; nothing is scored")
        Parallel(n_jobs=int(AR[1]))(delayed(score)(c) for c in COH); T = tables(); T.to_csv(os.path.join(OUT, "configurations.csv"), index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
        for k in [c for c in T.columns if c + " lo" in T]:
            T[k + "_"] = [f1(x) for x in T[[k, k + " lo", k + " hi"]].to_numpy()]
        print(T.set_index(["set", "configuration"])[[c for c in T.columns if c.endswith("_")]].T.to_string())
