import numpy as np, scipy.sparse as sp
import devcheck_replication
import mx4_reeval as m4
from devcheck_ctl import m3, cohort_meta, full_ev

COH8 = ("twente", "tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc")
RULES = ("timely", "single runs", "three_windows_6s", "single_window_2s")
PRE, RUN, REFR, Z1 = 8, 3, 5, 13
TIERS = (("element, position 5 s, history", True, 10, True), ("element, position 20 s, history", True, 40, True), ("element, history", True, None, True), ("element, time since episode", True, None, False), ("participant, time since episode", False, None, False))
MINC, CAP = 5, 400


class At:
    def __init__(self, ev, c):
        self.es = np.asarray(c); self.ea = ev.seg_start[self.es]
        last = np.maximum.accumulate(np.where(ev.fog, np.arange(ev.n), -1)); q = last[np.maximum(self.es - 1, 0)]
        self.pe = np.where((q >= self.ea) & (self.es > self.ea), q + 1, -1); self.has_pre = self.es > self.ea
        back = self.es[:, None] - 1 - np.arange(m3.PRE_W + m3.GAPS[m3.PRIMARY_GAP])[None, :]; self.back = np.where(back >= self.ea[:, None], back, -1)

    def fresh(self, streak):
        return (self.es - streak) >= self.pe


def triggers(ev, x):
    raw = x & np.r_[False, x[:-1]] & np.r_[False, False, x[:-2]] & (np.arange(ev.n) - ev.seg_start >= 2); t = np.flatnonzero(raw)
    if len(t) == 0:
        return raw
    k = np.flatnonzero(np.r_[True, (np.diff(t) > 1) | (ev.sid[t[1:]] != ev.sid[t[:-1]])]); s, e = t[k], t[np.r_[k[1:] - 1, len(t) - 1]]
    near = np.r_[False, (s[1:] - e[:-1] < REFR) & (ev.sid[s[1:]] == ev.sid[e[:-1]])]; phi = np.zeros(len(s), int)
    for _ in range(500):
        last = np.where(e - s >= phi, s + phi + (e - s - phi) // REFR * REFR, -10 ** 9); q = np.where(near, np.maximum(np.r_[-10 ** 9, last[:-1]] + REFR - s, 0), 0)
        if np.array_equal(q, phi):
            break
        phi = q
    else:
        raise RuntimeError("refractory step did not settle")
    o = t - np.repeat(s + phi, np.diff(np.r_[k, len(t)])); out = np.zeros(ev.n, bool); out[t[(o >= 0) & (o % REFR == 0)]] = True
    return out


def credit(ev, at, cue, rule, trig=None):
    if rule in ("timely", "single runs"):
        bk = np.where(at.back >= 0, cue[np.maximum(at.back, 0)], False); return m3.timely_flags(at, bk, merged=rule == "timely")
    lo, hi = np.maximum(at.ea, at.pe), at.es - 1
    a = np.r_[0, np.cumsum((triggers(ev, cue) if trig is None else trig) if rule == "three_windows_6s" else cue)]; z = np.minimum(np.maximum(at.es - (Z1 if rule == "three_windows_6s" else 5), lo), np.maximum(hi, 0))
    return (hi > lo) & (a[np.maximum(hi, 0)] - a[z] > 0)


VAR = {"B1": dict(cal=(10, 40, None), adj=None), "B5": dict(cal=(4, 10, 40, None), adj=None), "C1": dict(cal=(4, 10, 40, None), adj="add"), "C2": dict(cal=(4, 10, 40, None), adj="mult"), "D1": dict(cal=(4, 10, 40, None), adj="reg", lam=2.0), "D3": dict(cal=(4, 10, 40, None), adj="reg", lam=2.0, share=True), "D4": dict(cal=(4, 10, 40, None), adj="reg", lam=0.5, share=True)}
REGMAX = 30000
SEGMAX = 40


def hat(x, k):
    k = np.asarray(k, float); x = np.clip(np.asarray(x, float), k[0], k[-1]); j = np.clip(np.searchsorted(k, x, side="right") - 1, 0, len(k) - 2); w = (x - k[j]) / (k[j + 1] - k[j]); n = len(x); return sp.csr_matrix((np.r_[1 - w, w], (np.r_[np.arange(n), np.arange(n)], np.r_[j, j + 1])), shape=(n, len(k)))


def dummy(x):
    j = np.unique(x, return_inverse=True)[1]; return sp.csr_matrix((np.ones(len(j)), (np.arange(len(j)), j)), shape=(len(j), j.max() + 1))


def design(ev, el, off, since, prv, act, lam, share):
    prev = np.maximum(np.arange(ev.n) - 1, ev.seg_start); K, S = (0, 3, 6, 9, 12, 16, 20, 26, 34, 48, 70, 100, 160, 239), (0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 20, 40, 100, 400); H = hat(since, S); E = dummy(el[prev]); O = hat(off, K)
    X = [O, sp.diags(prv.astype(float)) @ H, sp.diags((~prv).astype(float)) @ H, E, dummy(ev.subj), dummy(ev.sid)]; pen = [1.0] * 5 + [lam]
    if share:
        q = (np.bincount(ev.sid, weights=ev.fog) / np.bincount(ev.sid))[ev.sid]; X += [hat(q, (0, 0.05, 0.15, 0.3, 0.5, 1)), sp.csr_matrix((q > 0).astype(float)[:, None])]; pen += [1.0, 1.0]
    if act is not None:
        st = ev.first | np.r_[True, act[1:] != act[:-1]]; i = np.flatnonzero(st); o = (np.arange(ev.n) - i[np.cumsum(st) - 1])[prev]; A = hat(o, K); a = act[prev]
        for v in np.unique(a):
            X.append(sp.diags((a == v).astype(float)) @ A); pen.append(1.0)
    return sp.hstack(X).tocsr(), np.concatenate([np.full(x.shape[1], q) for x, q in zip(X, pen)])


class Pseudo:
    def __init__(self, ev, el, cal=(4, 10, 40, None), adj=None, minc=MINC, lam=2.0, act=None, share=False):
        self.ev, self.adj = ev, adj; n = ev.n; el = np.unique(np.asarray(el), return_inverse=True)[1]; idx = np.arange(n); st = ev.first | np.r_[True, el[1:] != el[:-1]]; ist = np.flatnonzero(st)
        A = At(ev, idx); lo = np.maximum(A.ea, A.pe); self.since, self.prv, prev = idx - lo, A.pe >= 0, np.maximum(idx - 1, ev.seg_start); self.e1 = el[prev]; self.off = idx - ist[np.cumsum(st) - 1][prev]
        nxt = np.minimum.accumulate(np.where(np.isin(idx, ev.es), idx, 10 ** 9)[::-1])[::-1]; self.fs = (np.bincount(ev.sid, weights=ev.fog) > 0)[ev.sid]
        ok = ~ev.fog & ~ev.first & ~((nxt < ev.seg_start + ev.seg_len) & (nxt - idx <= PRE)); self.by = {s: np.flatnonzero(ok & (ev.subj == s)) for s in np.unique(ev.subj[ev.es])}
        self.steps = [(g, True, c) for g in (True, False) for c in cal] ; self.steps = self.steps[:len(cal)] + [(True, False, None)] + self.steps[len(cal):] + [(False, False, None)]
        self.minc = minc; self.at = At(ev, ev.es); R = [self.match(s) for s in ev.es]; self.tier = np.array([k for _, k in R]); self.nc = np.array([len(q) for q, _ in R]); self.ok = self.tier != -1; L = [q for q, _ in R]; self.S = None
        M, P = [], np.zeros(0, int)
        if adj == "reg":
            P = np.flatnonzero(ok); P = P if len(P) <= REGMAX else P[np.linspace(0, len(P) - 1, REGMAX).astype(int)]
        if adj in ("add", "mult"):
            segs, self.sidx = np.unique(ev.sid[ev.es], return_inverse=True); cs = np.flatnonzero(ok & self.fs); g = ev.sid[cs]; P, Q = [], []
            for j, s in enumerate(segs):
                q = cs[g == s]; q = q if len(q) <= SEGMAX else q[np.linspace(0, len(q) - 1, SEGMAX).astype(int)]; P.append(q); Q.append(np.full(len(q), j))
            P, Q = np.concatenate(P), np.concatenate(Q); M = [self.match(s)[0] for s in P]
        cols = np.concatenate(L + M + [P]).astype(int); u = np.unique(cols); self.ctrl = At(ev, u)

        def mat(L):
            r = np.repeat(np.arange(len(L)), [len(q) for q in L]); c = np.searchsorted(u, np.concatenate(L).astype(int)); W = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(L), len(u))); return sp.diags(1 / np.maximum(np.asarray(W.sum(1)).ravel(), 1)) @ W
        self.W = mat(L)
        if adj == "reg":
            X, pen = design(ev, el, self.off, self.since, self.prv, act, lam, share); XP = X[P]; F = np.linalg.inv((XP.T @ XP).toarray() + np.diag(pen)); D = (X[ev.es] - self.W @ X[u]).toarray() * (self.tier >= 0)[:, None]
            self.B, self.XT, self.pos = D @ F, XP.T.tocsr(), np.searchsorted(u, P)
        if adj in ("add", "mult"):
            self.G = sp.csr_matrix((np.ones(len(P)), (Q, np.arange(len(P)))), shape=(len(segs), len(P))); self.D = np.asarray(self.G.sum(1)).ravel(); self.Y = sp.csr_matrix((np.ones(len(P)), (np.arange(len(P)), np.searchsorted(u, P))), shape=(len(P), len(u))); self.WM = mat(M)
        for k in ("by", "since", "prv", "e1", "off", "fs"):
            delattr(self, k)

    def match(self, s):
        c0 = self.by[self.ev.subj[s]]; a = self.since[s]
        if a == 0 or len(c0) == 0:
            return c0[:0], -2 if a == 0 else -1
        c = c0[(self.since[c0] == a) if a <= Z1 else (np.abs(self.since[c0] - a) <= 4) if a <= 40 else self.since[c0] > 40]
        if a <= 40:
            c = c[self.prv[c] == self.prv[s]]
        f, e, d = self.fs[c], self.e1[c] == self.e1[s], np.abs(self.off[c] - self.off[s]); q, k = c[:0], -1
        for j, (g, te, tol) in enumerate(self.steps):
            m = (f | (not g)) & (e | (not te)) & (True if tol is None else d <= tol)
            if m.sum() >= self.minc:
                q, k = c[m], j; break
        if k == -1:
            r = c0[(np.abs(self.since[c0] - a) <= 2) if a <= Z1 else (np.abs(self.since[c0] - a) <= 10) if a <= 40 else self.since[c0] > 20]
            for hh in (True, False):
                w = r[(self.prv[r] == self.prv[s]) | (a > 40)] if hh else r
                if len(w):
                    q, k = w, len(self.steps) + (not hh); break
        return (q if len(q) <= CAP else q[np.linspace(0, len(q) - 1, CAP).astype(int)]), k

    def chance(self, y):
        m = self.W @ y
        if self.adj == "reg":
            m = m + self.B @ (self.XT @ y[self.pos])
        if self.adj == "add":
            m = m + (self.tier >= 0) * ((self.G @ (self.Y @ y - self.WM @ y)) / np.maximum(self.D, 1))[self.sidx]
        if self.adj == "mult":
            a, b = self.G @ (self.Y @ y), self.G @ (self.WM @ y); k = 5 * (b.sum() / max(self.D.sum(), 1)); m = np.minimum(m * ((a + k) / np.maximum(b + k, 1e-9))[self.sidx], 1)
        return m

    def score(self, cue, rules=RULES):
        t = triggers(self.ev, cue) if "three_windows_6s" in rules else None
        return {r: (credit(self.ev, self.at, cue, r, t).astype(float), self.chance(credit(self.ev, self.ctrl, cue, r, t).astype(float))) for r in rules}


def activity(c, meta):
    return meta["act_ref"].to_numpy() if c == "fogstar" else None


def element(meta):
    return meta["element"].to_numpy() if "element" in meta else meta["act_ref"].to_numpy()


if __name__ == "__main__":
    for c in COH8:
        m = cohort_meta(c); ev = full_ev(m)
        for v, kw in VAR.items():
            p = Pseudo(ev, element(m), act=activity(c, m), **kw); T = p.tier; print(f"{c:11s} {v} onsets {len(T)}; steps %", {k: round(100 * (T == k).mean(), 1) for k in np.unique(T)}, "controls q10/50", np.quantile(p.nc[T >= 0], [.1, .5]), flush=True)
