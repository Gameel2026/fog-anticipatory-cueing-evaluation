import os, sys, pickle, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import devcheck_newref_val as nv
import devcheck_newref as nr
from devcheck_newref import At, credit, triggers, cohort_meta, full_ev, m3, PRE, Z1
from devcheck_ctl import Parallel, delayed

OUT = os.path.join("results_devcheck", "v21"); PT = os.path.join(OUT, "general"); RU = ("three_windows_6s", "single_window_2s", "timely"); LEN = {"three_windows_6s": 13, "single_window_2s": 5, "timely": 12}


class General:
    def __init__(self, ev, pre=PRE):
        self.ev = ev; n = ev.n; idx = np.arange(n); A = self.A = At(ev, idx); lo = np.maximum(A.ea, A.pe); since = idx - lo; nxt = np.minimum.accumulate(np.where(np.isin(idx, ev.es), idx, 10 ** 9)[::-1])[::-1]; ok = ~ev.fog & ~ev.first & ~((nxt < ev.seg_start + ev.seg_len) & (nxt - idx <= pre)) & (since > 0); self.names, si = np.unique(ev.subj, return_inverse=True); self.ns = len(self.names); self.t = np.flatnonzero(ok); self.s = si[self.t]; self.since = since[self.t]; self.own_lo = lo[self.t]; self.back = A.back[self.t]; self.es = ev.es; self.e = si[ev.es]; self.a = since[ev.es]; self.prev = A.pe[ev.es] >= 0; self.cache = {}

    def groups(self, L):
        if L not in self.cache:
            a = np.minimum(self.a, L); G = []
            for v in np.unique(a[a > 0]):
                m = self.since >= v; cnt = np.bincount(self.s[m], minlength=self.ns); w = np.bincount(self.s, minlength=self.ns); G.append((int(v), np.flatnonzero(a == v), m, cnt, w))
            self.cache[L] = G
        return self.cache[L]

    def values(self, cue, rule, trig=None, plain=False):
        L = LEN[rule]; out = np.full(len(self.es), 0.0); mean = lambda y, m, c: np.bincount(self.s[m], weights=y[m].astype(float), minlength=self.ns) / np.maximum(c, 1)
        if rule == "timely":
            on = np.where(self.back >= 0, cue[np.maximum(self.back, 0)], False); mg = m3.merged_back(on) if hasattr(m3, "merged_back") else merged(on); run = np.cumprod(mg, axis=1).sum(1)
        else:
            c = np.r_[0, np.cumsum(triggers(self.ev, cue) if trig is None and rule == RU[0] else trig if rule == RU[0] else cue)]; hi = self.t - 1
        for v, k, m, cnt, w in self.groups(L):
            if plain:
                m, cnt = np.ones(len(self.t), bool), w
            for pv in (True, False):
                q = k[self.prev[k] == pv]
                if len(q) == 0:
                    continue
                if rule == "timely":
                    r = np.minimum(run, self.since) if plain else run if pv else np.minimum(run, v); y = on[:, 0] & (r >= 2) & (r <= 8) & ((run <= (self.since if plain else v)) | (not pv))
                else:
                    z = np.maximum(self.t - v, self.own_lo) if not plain else np.maximum(self.t - L, self.own_lo); y = c[hi] - c[np.minimum(z, hi)] > 0
                f = mean(y, m, cnt); f = np.where(cnt > 0, f, np.nan); out[q] = f[self.e[q]]
        return out


def merged(on):
    m = on.copy(); w = on.shape[1]
    for i in range(w):
        for k in range(i + 2, min(i + 5, w)):
            m[:, i + 1:k] |= (on[:, i] & on[:, k])[:, None]
    return m


def slow(ev, G, cue, rule, k):
    e = ev.es[k]; s = ev.subj[e]; a = min(int(G.a[k]), LEN[rule]); T = triggers(ev, cue) if rule == RU[0] else cue; v = []
    if a == 0:
        return 0.0
    for t in range(ev.n):
        if ev.subj[t] != s or ev.fog[t] or t == ev.seg_start[t]:
            continue
        lo = ev.seg_start[t]; j = t - 1
        while j >= lo and not ev.fog[j]:
            j -= 1
        lo = j + 1; z = t
        while z < ev.seg_start[t] + ev.seg_len[t] and z - t <= PRE and not ev.fog[z]:
            z += 1
        if (z < ev.seg_start[t] + ev.seg_len[t] and z - t <= PRE) or t - lo < a:
            continue
        if rule != "timely":
            v.append(any(T[i] for i in range(t - a, t - 1)))
        else:
            b = [bool(cue[t - 1 - i]) if t - 1 - i >= ev.seg_start[t] else False for i in range(12)]; run = 0; i = 0
            while i < 12 and b[i]:
                run = i + 1; nx = [d for d in range(1, 5) if i + d < 12 and b[i + d]]
                if not nx:
                    break
                i += nx[0]
            r = run if G.prev[k] else min(run, a); v.append(b[0] and 2 <= r <= 8 and (run <= a or not G.prev[k]))
    return float(np.mean(v)) if v else np.nan


def check(c):
    ev = full_ev(cohort_meta(c)); G = General(ev); r = np.random.default_rng(2); w = 0; o = np.random.default_rng(3).choice(len(ev.es), 8, replace=False); on = np.zeros(0)
    for f in (0.15, 0.5):
        cue = m3.markov(ev.n, r, f); assert np.array_equal(merged(np.where(G.back >= 0, cue[np.maximum(G.back, 0)], False))[:, 0], cue[G.t - 1])
        for u in RU:
            y = G.values(cue, u); w = max(w, max(abs(y[k] - slow(ev, G, cue, u, k)) for k in o))
    print(c, "episodes", len(ev.es), "general share without any eligible moment", int(np.isnan(y).sum()), "| fast against plain, largest difference", f"{w:.1e}", flush=True)


CACHE = {}


def vjob(c, g, a, b):
    nv.VARS = ("D3",)
    if c not in CACHE:
        nr.PRE = 20; C = nv.Cohort(c); CACHE[c] = (C, General(C.ev, 20))
    C, G = CACHE[c]; ev = C.ev; R = C.P["D3"]; at = At(ev, ev.es); out = []
    for rep in range(a, b):
        r = np.random.default_rng([20261228, nv.COH8.index(c), (nv.GEN + nv.ANT).index(g), rep]); base = None
        if g in nv.ANT:
            base, cue = C.anticipate(r, 0.1 if g == "ANT 10%" else 0.2)
        else:
            cue = C.gen(g, r)
        t = triggers(ev, cue); S = R.score(cue, RU); tb = triggers(ev, base) if base is not None else None
        for u in RU:
            o, m = S[u]; m = np.where(R.ok, m, o); y = np.where(R.tier == -1, o, G.values(cue, u, t)); p = np.where(R.tier == -1, o, G.values(cue, u, t, plain=True)); y, p = np.where(np.isnan(y), m, y), np.where(np.isnan(p), m, p); out.append((c, g, u, rep, cue.mean(), len(o), o.sum(), y.sum(), m.sum(), p.sum(), 0 if base is None else o.sum() - credit(ev, at, base, u, tb).sum()))
    return out


def ljob(c, a, b):
    import devcheck_v20val as lv
    nv.VARS = ("D3",)
    if c not in CACHE:
        nr.PRE = 20; C = nv.Cohort(c); CACHE[c] = (C, General(C.ev, 20))
    C, G = CACHE[c]; R = C.P["D3"]; out = []
    for i, g in enumerate(lv.G):
        for f in lv.LV:
            for rep in range(a, b):
                cue = lv.gen(C, g, f, np.random.default_rng([20261227, nv.COH8.index(c), i, int(100 * f), rep])); t = triggers(C.ev, cue); S = R.score(cue, RU)
                for u in RU:
                    o, m = S[u]; m = np.where(R.ok, m, o); y = np.where(R.tier == -1, o, G.values(cue, u, t)); y = np.where(np.isnan(y), m, y); out.append((c, g, f, u, rep, cue.mean(), len(o), o.sum(), y.sum(), m.sum()))
    return out


if __name__ == "__main__":
    os.makedirs(PT, exist_ok=True)
    if AR[0] == "check":
        [check(c) for c in AR[1].split(",")]
    if AR[0] == "validate":
        n, jobs = int(AR[1]), int(AR[2]); cs = [c for c in nv.COH8 if c != "twente"]; J = [(c, g, a, a + 10) for c in cs for g in nv.GEN + nv.ANT if g != "G-ACT" or c == "fogstar" for a in range(0, n, 10)]; t = time.time(); D = pd.DataFrame([x for o in Parallel(n_jobs=jobs)(delayed(vjob)(*j) for j in J) for x in o], columns=["cohort", "generator", "rule", "rep", "on", "episodes", "credited", "general", "matched", "general, full zone", "added"]); D.to_csv(os.path.join(OUT, "parts_validation_10s.csv"), index=False); print(f"{time.time() - t:.0f} s")
        F = D[~D.cohort.isin(["stanford", "abc"])].groupby(["rule", "generator"], sort=False)[["episodes", "credited", "general", "matched", "general, full zone", "added"]].sum(); e = F.episodes; P = pd.DataFrame({"credited": F.credited, "part 1": F.general, "part 2": F.matched - F.general, "part 3": F.credited - F.matched, "added": F.added, "part 2 without the zone correction": F.matched - F["general, full zone"]}).div(e, axis=0) * 100; print(P.round(2).to_string())
        D["p2"], D["p3"] = 100 * (D.matched - D.general) / D.episodes, 100 * (D.credited - D.matched - D.added) / D.episodes; B = D[D.generator == "G0"].groupby(["cohort", "rule"])[["p2", "p3"]].mean(); print(B.round(2).to_string())
    if AR[0] == "levels":
        n, jobs = int(AR[1]), int(AR[2]); cs = [c for c in nv.COH8 if c != "twente"]; t = time.time(); D = pd.DataFrame([x for o in Parallel(n_jobs=jobs)(delayed(ljob)(c, a, a + 5) for c in cs for a in range(0, n, 5)) for x in o], columns=["cohort", "generator", "level", "rule", "rep", "on", "episodes", "credited", "general", "matched"]); D.to_csv(os.path.join(OUT, "parts_validation_levels_10s.csv"), index=False); print(f"{time.time() - t:.0f} s"); F = D[~D.cohort.isin(["stanford", "abc"])].groupby(["rule", "generator", "level"], sort=False)[["episodes", "credited", "general", "matched"]].sum(); print((pd.DataFrame({"credited": F.credited, "part 1": F.general, "part 2": F.matched - F.general, "part 3": F.credited - F.matched}).div(F.episodes, axis=0) * 100).round(2).to_string())
