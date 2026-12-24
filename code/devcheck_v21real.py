import os, sys, pickle, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import devcheck_newref as nr
import devcheck_refit as rf
import mx_burden as mb
from devcheck_newref import credit, triggers, m3, cohort_meta
from devcheck_v20score import points, CUES, CTL, PT
from devcheck_v21parts import General, RU
from devcheck_ctl import Parallel, delayed
OUT = os.path.join("results_devcheck", "v21"); GP = os.path.join(OUT, "parts"); SEEDS = (42, 1, 2, 3, 4); LAB = ("tdcsfog", "multimodal", "defog", "fogstar")


def both(R, G, ev, q):
    o = {}; t = triggers(ev, q)
    for u in RU:
        y = credit(ev, R.p.ctrl, q, u, t).astype(float); ob = credit(ev, R.p.at, q, u, t).astype(float); z = R.parts(y, ob); m = np.where(R.p.ok, R.p.chance(y), ob)
        for k, plain in (("g", False), ("f", True)):
            g = np.where(R.p.tier == -1, ob, G.values(q, u, t, plain=plain)); o[u, k] = np.bincount(R.e, weights=np.where(np.isnan(g), m, g), minlength=R.ns)
        o[u, "z"] = z
    return o


def split(c, pre, seeds):
    nr.PRE = pre; f = lambda s: os.path.join(GP, f"{c}_seed{s}_x{pre}.npz"); todo = [s for s in seeds if not os.path.exists(f(s))]
    if not todo:
        return
    t0 = time.time(); R, ev = rf.make(c); G = General(ev, pre); worst = 0
    if pre != 8:
        np.savez(os.path.join(rf.OUT, f"{c}_x{pre}.npz"), **R.const())
    for sd in todo:
        Q = {k: np.unpackbits(b, count=n).astype(bool) for k, (b, n) in pickle.load(open(os.path.join(CUES, f"{c}_seed{sd}.pkl"), "rb")).items()}; P = points(Q, rf.cstar(c, sd)); old = np.load(os.path.join(PT, f"{c}_seed{sd}.npz")); M, out = {}, {}
        for (n, v, p), (mix, x) in P.items():
            if v != "main":
                continue
            for u in RU:
                for k in "zgf":
                    a = 0
                    for key, w in mix:
                        if w:
                            if key not in M:
                                M[key] = both(R, G, ev, Q[key])
                            a = a + w * M[key][u, k]
                    out[f"{n}|{p}|{u}|{k}"] = a.astype(np.float32)
                if pre == 8:
                    worst = max(worst, np.abs(out[f"{n}|{p}|{u}|z"] - old[f"{n}|main|{p}|{u}"]).max())
        out["lost"] = np.array([(R.p.tier == -1).sum(), len(R.e)]); np.savez(f(sd), **out)
    print(time.strftime("%H:%M:%S"), c, "exclusion", pre * 0.5, "s;", f"{time.time() - t0:.0f} s; episodes without control time", int((R.p.tier == -1).sum()), "of", len(R.e), "" if pre != 8 else f"; largest difference from the v20 parts {worst:.1e}", flush=True)


def labels(c):
    m = cohort_meta(c); e = m["element"].astype(str).to_numpy() if "element" in m else m["act_ref"].astype(str).to_numpy()
    if c == "fogstar":
        e = np.char.add(np.char.add(e.astype(str), " / "), m["act_ref"].astype(str).to_numpy().astype(str))
    return np.unique(e, return_inverse=True)


def spans(ev, s, n):
    e = np.minimum(s + n, ev.seg_start[s] + ev.seg_len[s]); d = np.zeros(ev.n + 1, int); np.add.at(d, s, 1); np.add.at(d, e, -1); return np.cumsum(d)[:-1] > 0


class SensorFree:
    def __init__(self, c, ev):
        self.ev = ev; self.names, el = labels(c); self.el = el; K = len(self.names); si = np.unique(ev.subj, return_inverse=True)[1]; self.si = si; N = si.max() + 1; W, F, O = np.zeros((N, K)), np.zeros((N, K)), np.zeros((N, K)); np.add.at(W, (si, el), 1); np.add.at(F, (si, el), ~ev.fog); np.add.at(O, (si[ev.es], el[ev.es]), 1); self.W = W.sum(0) - W; f = F.sum(0) - F; o = O.sum(0) - O; r = o.sum(1, keepdims=True) / f.sum(1, keepdims=True); self.r = np.where(f > 0, o / np.maximum(f, 1), r); self.total = (O.sum(0), F.sum(0), W.sum(0))

    def steady(self, c, rng):
        p = np.zeros_like(self.r)
        for i in range(len(p)):
            left = c * self.W[i].sum()
            for k in np.argsort(-self.r[i], kind="stable"):
                if self.W[i, k] > 0:
                    p[i, k] = min(1, left / self.W[i, k]); left -= p[i, k] * self.W[i, k]
        q = p[self.si, self.el]; x = q >= 1 - 1e-9; m = (q > 0) & ~x; h = np.minimum(1, -np.log(1 - np.minimum(q[m], 0.999)) / 6.0); s = np.zeros(self.ev.n, bool); s[m] = rng.random(m.sum()) < h; s = np.flatnonzero(s); return x | (spans(self.ev, s, rng.geometric(1 / 6.0, len(s))) & m)

    def proportional(self, c, rng):
        a = np.zeros(len(self.r))
        for i in range(len(a)):
            lo, hi, w = 1e-3, 1e7, self.W[i] / self.W[i].sum()
            for _ in range(60):
                q = np.sqrt(lo * hi); lo, hi = (q, hi) if (w * (1 - np.exp(-6 * q * self.r[i]))).sum() < c else (lo, q)
            a[i] = q
        s = np.flatnonzero(rng.random(self.ev.n) < np.minimum(1, (a[:, None] * self.r)[self.si, self.el])); return spans(self.ev, s, rng.geometric(1 / 6.0, len(s)))


def sensorfree(c, reps):
    nr.PRE = 8; f = os.path.join(GP, f"{c}_sensorfree.npz"); t0 = time.time(); R, ev = rf.make(c); G = General(ev); B = SensorFree(c, ev); out = {}
    for i, n in enumerate(CTL):
        on = np.mean([np.unpackbits(*[pickle.load(open(os.path.join(CUES, f"{c}_seed{s}.pkl"), "rb"))[n, "main", "primary"][0]], count=ev.n).mean() for s in SEEDS])
        for j, k in enumerate(("steady", "proportional")):
            A, x = {}, []
            for r in range(reps):
                q = getattr(B, k)(on, np.random.default_rng([20261224, i, j, r])); x.append((q.mean(), q[~ev.fog].mean())); m = both(R, G, ev, q)
                for a, v in m.items():
                    A[a] = A.get(a, 0) + v / reps
            for (u, a), v in A.items():
                out[f"{n}|{k}|{u}|{a}"] = v
            out[f"{n}|{k}|on"] = np.r_[on, np.mean(x, axis=0)]
    np.savez(f, **out); o, g, w = B.total; print(time.strftime("%H:%M:%S"), c, f"{time.time() - t0:.0f} s; onsets per hour outside FoG:", {str(a): round(float(x / max(y, 1) * 7200), 1) for a, x, y in zip(B.names, o, g)}, flush=True)


if __name__ == "__main__":
    os.makedirs(GP, exist_ok=True); CS = AR[1].split(",")
    if AR[0] == "split":
        Parallel(n_jobs=int(AR[2]))(delayed(split)(c, p, SEEDS) for c in CS for p in (8, 20))
    if AR[0] == "sensorfree":
        Parallel(n_jobs=int(AR[2]))(delayed(sensorfree)(c, 20) for c in CS)
