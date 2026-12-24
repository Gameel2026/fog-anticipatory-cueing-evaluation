import os, sys, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd, scipy.sparse as sp
from joblib import Parallel, delayed
from devcheck_newref import hat, dummy

COH = ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc"); OUT = os.path.join("results_devcheck", "pardoel"); DATA = os.path.join(OUT, "data")
ZONE, REFR, AHEAD, EXACT, CLOSE = 30, 13, 20, 33, 100
CAL = (10, 25, 100, None); MINC, CAP, REGMAX = 5, 400, 30000
KP = tuple(2.5 * k for k in (0, 3, 6, 9, 12, 16, 20, 26, 34, 48, 70, 100, 160, 239)); KS = tuple(2.5 * k for k in (0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 20, 40, 100, 400))


class Steps:
    def __init__(self, c):
        Z = np.load(os.path.join(DATA, f"{c}.npz")); self.c = c; self.subj, self.sid, self.fog, self.el, self.act, tr = (Z[k] for k in ("subj", "sid", "fog", "element", "act", "tr")); n = self.n = len(self.sid); self.first = np.r_[True, self.sid[1:] != self.sid[:-1]]; st = np.flatnonzero(self.first); L = np.diff(np.r_[st, n]); self.a, self.len = np.repeat(st, L), np.repeat(L, L); idx = np.arange(n)
        E = Z["episodes"]; self.es, self.ee, self.ep_subj = st[E[:, 0]] + E[:, 2], st[E[:, 0]] + E[:, 3], E[:, 1]; self.late = E[:, 2] >= E[:, 6]; self.es = np.minimum(self.es, st[E[:, 0]] + E[:, 6] - 1)
        last = np.maximum.accumulate(np.where(self.fog, idx, -1)); prev = np.r_[-1, last[:-1]]; f = np.where((prev >= self.a) & ~self.first, prev + 1, -1); t = np.where(tr >= 0, self.a + tr, -1); lo = np.maximum(np.maximum(self.a, f), t); self.kind = np.where(t > np.maximum(self.a, f), 2, np.where(f > self.a, 1, 0)); self.lo = np.minimum(lo, idx); self.steps_per_s = 5


def triggers(S, x):
    raw = x & np.r_[False, x[:-1]] & np.r_[False, False, x[:-2]] & (np.arange(S.n) - S.a >= 2); t = np.flatnonzero(raw); out = np.zeros(S.n, bool)
    if len(t) == 0:
        return out
    k = np.flatnonzero(np.r_[True, (np.diff(t) > 1) | (S.sid[t[1:]] != S.sid[t[:-1]])]); s, e = t[k], t[np.r_[k[1:] - 1, len(t) - 1]]; free = -1
    for a, b in zip(s.tolist(), e.tolist()):
        p = a if (free < 0 or S.sid[a] != sg) else max(a, free); sg = S.sid[a]
        if p <= b:
            q = np.arange(p, b + 1, REFR); out[q] = True; free = int(q[-1]) + REFR
        elif S.a[a] > free - REFR:
            free = -1
    return out


def credit(S, at, trig):
    c = np.r_[0, np.cumsum(trig)]; return c[at] - c[np.minimum(np.maximum(S.lo[at], at - ZONE), at)] > 0


class Ref:
    def __init__(self, S, minc=MINC, lam=2.0):
        self.S, self.minc = S, minc; n = S.n; idx = np.arange(n); q = S.el; st = S.first | np.r_[True, q[1:] != q[:-1]]; ist = np.flatnonzero(st); before = np.maximum(idx - 1, S.a); self.e1 = q[before]; self.off = idx - ist[np.cumsum(st) - 1][before]; self.since = idx - S.lo; share = (np.bincount(S.sid, weights=S.fog) / np.bincount(S.sid))[S.sid]; self.fs = share > 0
        on = np.zeros(n, bool); on[S.es] = True; nxt = np.minimum.accumulate(np.where(on, idx, 10 ** 9)[::-1])[::-1]; usable = ~S.fog & ~S.first & ~((nxt < S.a + S.len) & (nxt - idx <= AHEAD)) & (self.since > 0)
        self.by = {s: np.flatnonzero(usable & (S.subj == s)) for s in np.unique(S.ep_subj)}; self.steps = [(True, True, c) for c in CAL] + [(True, False, None)] + [(False, True, c) for c in CAL] + [(False, False, None)]
        R = [self.match(i, s) for i, s in zip(S.es, S.ep_subj)]; L = [r[0] for r in R]; self.tier = np.array([r[1] for r in R]); self.ok = self.tier != -1; P = np.flatnonzero(usable); P = P if len(P) <= REGMAX else P[np.linspace(0, len(P) - 1, REGMAX).astype(int)]; u = self.u = np.unique(np.concatenate(L + [P]).astype(int)); self.nc = np.array([len(x) for x in L])
        r = np.repeat(np.arange(len(L)), self.nc); W = sp.csr_matrix((np.ones(len(r)), (r, np.searchsorted(u, np.concatenate(L).astype(int)))), shape=(len(L), len(u))); self.W = sp.diags(1 / np.maximum(self.nc, 1)) @ W
        H = hat(self.since, KS); X = [hat(self.off, KP)] + [sp.diags((S.kind == k).astype(float)) @ H for k in ((1, 0, 2) if (S.kind == 2).any() else (1, 0))] + [dummy(q[before]), dummy(S.subj), dummy(S.sid)]; self.k1 = sum(x.shape[1] for x in X[:-2]); self.nl = X[-2].shape[1] + X[-1].shape[1]; pen = [1.0] * (len(X) - 1) + [lam]; X += [hat(share, (0, 0.05, 0.15, 0.3, 0.5, 1)), sp.csr_matrix((share > 0).astype(float)[:, None])]; pen += [1.0, 1.0]
        if S.c == "fogstar":
            a = S.act; st = S.first | np.r_[True, a[1:] != a[:-1]]; i = np.flatnonzero(st); A = hat((idx - i[np.cumsum(st) - 1])[before], KP)
            for v in np.unique(a[before]):
                X.append(sp.diags((a[before] == v).astype(float)) @ A); pen.append(1.0)
        self.pen = np.concatenate([np.full(x.shape[1], p) for x, p in zip(X, pen)]); X = self.X = sp.hstack(X).tocsr(); XP = X[P]; F = np.linalg.inv((XP.T @ XP).toarray() + np.diag(self.pen)); D = (X[S.es] - self.W @ X[u]).toarray() * (self.tier >= 0)[:, None]; self.B, self.XT, self.P, self.pos = D @ F, XP.T.tocsr(), P, np.searchsorted(u, P)

    def match(self, s, who):
        c0 = self.by[who]; a = self.since[s]; k0 = self.S.kind
        if a == 0:
            return c0[:0], -2
        if len(c0) == 0:
            return c0, -1
        g = np.abs(self.since[c0] - a); c = c0[(g <= 1) if a <= EXACT else (g <= 10) if a <= CLOSE else self.since[c0] > CLOSE]
        if a <= CLOSE:
            c = c[k0[c] == k0[s]]
        f, e, d = self.fs[c], self.e1[c] == self.e1[s], np.abs(self.off[c] - self.off[s])
        for j, (gg, te, tol) in enumerate(self.steps):
            m = (f | (not gg)) & (e | (not te)) & (True if tol is None else d <= tol)
            if m.sum() >= self.minc:
                return thin(c[m]), j
        r = c0[(g <= 5) if a <= EXACT else (g <= 25) if a <= CLOSE else self.since[c0] > CLOSE // 2]
        for j, w in enumerate((r[(k0[r] == k0[s]) | (a > CLOSE)], r)):
            if len(w):
                return thin(w), len(self.steps) + j
        return c0[:0], -1

    def score(self, cue):
        t = triggers(self.S, cue); o = credit(self.S, self.S.es, t).astype(float); y = credit(self.S, self.u, t).astype(float); z = self.W @ y + self.B @ (self.XT @ y[self.pos]); return o, np.where(self.ok, z, o)


def thin(x):
    return x if len(x) <= CAP else x[np.linspace(0, len(x) - 1, CAP).astype(int)]


def markov(n, r, f, mean):
    m = int(n / mean * 2 + 50); up = f / (mean * (1 - f)); on, off = r.geometric(1 / mean, m), r.geometric(min(up, 1), m); L = np.empty(2 * m, int); L[::2], L[1::2] = (on, off) if r.random() < f else (off, on); v = np.tile([L[0] is None, False], m); v[::2] = True
    if not np.array_equal(L[::2], on):
        v = ~v
    x = np.repeat(v, L)
    return x[:n] if len(x) >= n else np.r_[x, markov(n - len(x), r, f, mean)]


GEN = ("random", "timing", "task", "detector", "advance"); LV = (0.10, 0.20, 0.40, 0.60); RUNS = (5, 15); CACHE = {}


class Cohort:
    def __init__(self, c):
        S = self.S = Steps(c); self.R = Ref(S); self.K = {}; st = S.first | np.r_[True, S.el[1:] != S.el[:-1]]; i = np.flatnonzero(st); off = np.minimum(np.arange(S.n) - i[np.cumsum(st) - 1], 599); p = pd.factorize(S.subj)[0]; N = p.max() + 1; on = np.zeros(S.n); on[S.es] = 1; W, O = np.zeros((N, 60)), np.zeros((N, 60)); np.add.at(W, (p, off // 10), 1); np.add.at(O, (p, off // 10), on); self.hz = ((O.sum(0) - O + 0.5) / (W.sum(0) - W + 1))[p, np.minimum(off + 10, 599) // 10]; self.ht = ((np.bincount(S.el[S.es], minlength=S.el.max() + 1) + 0.5) / np.maximum(np.bincount(S.el), 1))[S.el]

    def spans(self, s, L):
        S = self.S; d = np.zeros(S.n + 1, int); np.add.at(d, s, 1); np.add.at(d, np.minimum(s + L, S.a[s] + S.len[s]), -1); return np.cumsum(d)[:-1] > 0

    def detect(self, x, r, mean):
        S = self.S; x = x.copy(); l = r.integers(0, 6, len(S.es)); t = r.geometric(1 / mean, len(S.es))
        for a, b, i, j, z in zip(S.es, S.ee, l, t, S.a[S.es] + S.len[S.es]):
            if a + i < b:
                x[a + i:min(b + j, z)] = True
        return x

    def gen(self, g, f, mean, r):
        S = self.S
        if g == "random":
            return markov(S.n, r, f, mean), None
        if g in ("detector", "advance"):
            d = self.detect(np.zeros(S.n, bool), np.random.default_rng(5), mean).mean(); x = self.detect(markov(S.n, r, max((f - d) / (1 - d), 0.01), mean), r, mean)
            if g == "detector":
                return x, None
            y = x.copy()
            for i in np.flatnonzero(r.random(len(S.es)) < 0.15):
                y[max(S.lo[S.es[i]], S.es[i] - r.integers(4, 15)):S.es[i] + 1] = True
            return y, x
        h = self.hz if g == "timing" else self.ht
        if (g, f, mean) not in self.K:
            lo, hi, q = 1e-4, 1e3, np.random.default_rng(777)
            for _ in range(22):
                a = np.sqrt(lo * hi); s = np.flatnonzero(q.random(S.n) < np.minimum(1, a * h)); lo, hi = (a, hi) if self.spans(s, q.geometric(1 / mean, len(s))).mean() < f else (lo, a)
            self.K[g, f, mean] = a
        s = np.flatnonzero(r.random(S.n) < np.minimum(1, self.K[g, f, mean] * h)); return self.spans(s, r.geometric(1 / mean, len(s))), None


def job(c, a, b):
    if c not in CACHE:
        CACHE[c] = Cohort(c)
    C = CACHE[c]; out = []
    for i, g in enumerate(GEN):
        for f in LV:
            for mean in RUNS:
                for rep in range(a, b):
                    r = np.random.default_rng([20261225, COH.index(c), i, int(100 * f), mean, rep]); x, base = C.gen(g, f, mean, r); o, z = C.R.score(x); true = 0 if base is None else o.sum() - credit(C.S, C.S.es, triggers(C.S, base)).sum(); out.append((c, g, f, mean, rep, x.mean(), len(o), o.sum(), z.sum(), true))
    return out


def slow(S, x):
    T, last, free = [], None, -10 ** 9
    for i in range(S.n):
        if S.sid[i] != last:
            last, free = S.sid[i], -10 ** 9
        if i - S.a[i] >= 2 and x[i] and x[i - 1] and x[i - 2] and 0.2 * (i - free) >= 2.5:
            T.append(i); free = i
    T = np.array(T, int); t = np.zeros(S.n, bool); t[T] = True; return t, np.array([((T >= max(S.lo[e], e - 30)) & (T < e)).any() for e in S.es])


if __name__ == "__main__":
    if AR[0] == "check":
        for c in AR[1].split(","):
            C = Cohort(c); S = C.S; r = np.random.default_rng(3)
            for mean in RUNS:
                for f in (0.2, 0.6):
                    x = markov(S.n, r, f, mean); t, o = slow(S, x); assert np.array_equal(t, triggers(S, x)) and np.array_equal(o, credit(S, S.es, t)); print(c, "fast = plain; on", round(x.mean(), 3), "target", f, "mean run", round(x.sum() / (x & ~np.r_[False, x[:-1]]).sum(), 1), "wanted", mean, "triggers", t.sum())
            q = C.R.tier; t0 = time.time(); C.R.score(x); print(c, "steps", S.n, "episodes", len(q), "no decision before onset", (q == -2).sum(), "no control time", (q == -1).sum(), "first four matching steps %", round(100 * np.isin(q[q >= 0], range(4)).mean(), 1), "control times median", np.median(C.R.nc[q >= 0]), f"{time.time() - t0:.2f} s per score", flush=True)
    else:
        n, step, jobs = int(AR[0]), 5, int(AR[1]); cs = AR[2].split(",") if len(AR) > 2 else COH; t = time.time(); D = pd.DataFrame([x for o in Parallel(n_jobs=jobs)(delayed(job)(c, a, min(a + step, n)) for c in cs for a in range(0, n, step)) for x in o], columns=["cohort", "generator", "level", "run", "rep", "on", "episodes", "credited", "chance", "added"]); D.to_csv(os.path.join(OUT, f"validation_{'all' if len(AR) < 3 else AR[2]}.csv"), index=False); print(f"{time.time() - t:.0f} s")
        D["bias"] = 100 * (D.credited - D.chance - D.added) / D.episodes; F = D[~D.cohort.isin(["stanford", "abc"])]
        P = F.groupby(["generator", "level", "run"], sort=False).apply(lambda q: pd.Series({"on": q.on.mean(), "credited": 100 * q.credited.sum() / q.episodes.sum(), "bias": 100 * (q.credited - q.chance - q.added).sum() / q.episodes.sum(), "added": 100 * q.added.sum() / q.episodes.sum()})); print(P.round(2).to_string()); B = D.groupby(["cohort", "generator", "level", "run"]).bias.agg(["mean", "sem"]); print(B.iloc[(-B["mean"].abs()).argsort()].head(12).round(2).to_string())
