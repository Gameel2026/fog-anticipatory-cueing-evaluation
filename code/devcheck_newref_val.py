import os, sys, time
ARGS = sys.argv[1:]
import numpy as np, pandas as pd
from devcheck_newref import *
from devcheck_ctl import Parallel, delayed
OUT = os.path.join("results_devcheck", "newref"); NS = int(os.environ.get('NS', '10')); BASE = int(os.environ.get('SEEDBASE', '20261224'))
DET = [(l, t, f) for l in ("fast", "slow") for t in ("none", "tail") for f in (0.1, 0.3)]
GEN = ["G0", "G-TASK", "G-TIME", "G-ACT"] + [f"DET {l} {t} {int(100 * f)}%" for l, t, f in DET] + ["DET task", "DET timing", "DET participant", "DET segment"]; ANT = ["ANT 10%", "ANT 20%"]


class Cohort:
    def __init__(self, c):
        self.c = c; m = cohort_meta(c); ev = self.ev = full_ev(m); self.act = m["act"].to_numpy(); el = self.el = np.unique(element(m), return_inverse=True)[1]; self.P = {v: Pseudo(ev, el, act=activity(c, m), **VAR[v]) for v in VARS}
        st = ev.first | np.r_[True, el[1:] != el[:-1]]; self.ist = np.flatnonzero(st); self.inst = np.cumsum(st) - 1; self.off = np.arange(ev.n) - self.ist[self.inst]; self.ilen = np.diff(np.r_[self.ist, ev.n]); self.ityp = el[self.ist]
        subj = pd.factorize(ev.subj)[0]; N = subj.max() + 1; o = np.minimum(self.off, 239); on = np.zeros(ev.n, bool); on[ev.es] = True; W, O = np.zeros((N, 240)), np.zeros((N, 240)); np.add.at(W, (subj, o), 1); np.add.at(O, (subj, o), on)
        self.hz = ((O.sum(0) - O + 0.5) / (W.sum(0) - W + 1))[subj, np.minimum(o + 4, 239)]; lo, hi, r = 0.001, 500.0, np.random.default_rng(777)
        for _ in range(30):
            self.C = np.sqrt(lo * hi); lo, hi = (self.C, hi) if self.gtime(r).mean() < 0.30 else (lo, self.C)
        self.pid = subj; self.ep_p = pd.factorize(ev.subj)[0][ev.es]; self.np_ = N; self.seg = ev.sid
        q = np.bincount(subj, weights=ev.fog, minlength=N) / np.bincount(subj); self.rp = 0.05 + 0.40 * (np.argsort(np.argsort(q)) / max(N - 1, 1)); s = np.bincount(ev.sid, weights=ev.fog) / np.bincount(ev.sid); self.rs = 0.08 + 0.4 * np.minimum(s / 0.4, 1)

    def spans(self, s, lens):
        ev = self.ev; e = np.minimum(s + lens, ev.seg_start[s] + ev.seg_len[s]); d = np.zeros(ev.n + 1, int); np.add.at(d, s, 1); np.add.at(d, e, -1); return np.cumsum(d)[:-1] > 0

    def gtime(self, r):
        s = np.flatnonzero(r.random(self.ev.n) < np.minimum(1, self.C * self.hz)); return self.spans(s, r.geometric(1 / 6.0, len(s)))

    def varied(self, r, rate, unit):
        s = np.flatnonzero(r.random(self.ev.n) < np.minimum(1, -np.log(1 - rate[unit]) / 6.0)); return self.spans(s, r.geometric(1 / 6.0, len(s)))

    def detect(self, r, x, lat, tail):
        ev = self.ev; x = x.copy(); L = r.integers(0, 3, len(ev.es)) if lat == "fast" else r.integers(2, 7, len(ev.es)); T = r.geometric(1 / 6.0, len(ev.es)) if tail == "tail" else np.zeros(len(ev.es), int)
        for a, b, l, t, end in zip(ev.es, ev.ee, L, T, ev.seg_start[ev.es] + ev.seg_len[ev.es]):
            if a + l < b:
                x[a + l:min(b + t, end)] = True
        return x

    def gen(self, g, r):
        ev = self.ev
        if g == "G0": return m3.gen_G0(ev, r)
        if g == "G-TASK": return m4.gen_gtask(ev, self.el, r)
        if g == "G-TIME": return self.gtime(r)
        if g == "G-ACT": return m3.gen_GACT(ev, self.act, r)
        if g == "DET task": return self.detect(r, m4.gen_gtask(ev, self.el, r), "fast", "tail")
        if g == "DET timing": return self.detect(r, self.gtime(r), "fast", "tail")
        if g == "DET participant": return self.detect(r, self.varied(r, self.rp, self.pid), "fast", "tail")
        if g == "DET segment": return self.detect(r, self.varied(r, self.rs, self.seg), "fast", "tail")
        _, l, t, f = g.split(); return self.detect(r, m3.markov(ev.n, r, float(f[:-1]) / 100), l, t)

    def anticipate(self, r, q):
        ev = self.ev; x = self.detect(r, m3.markov(ev.n, r, 0.2), "fast", "tail"); y = x.copy(); lo = np.maximum(ev.ea, ev.pe); u = r.random(len(ev.es)) < q
        for s, a, k in zip(ev.es[u], lo[u], r.integers(2, 9, u.sum())):
            y[max(a, s - k):s + 1] = True
        return x, y

    def moved(self, cue, r, how):
        ev = self.ev; n = ev.n; idx = np.arange(n); last = np.maximum.accumulate(np.where(~cue | ev.fog | ev.first, idx, -1)); base = np.maximum(last, 0); tail = cue & ~ev.fog & ev.fog[base] & (base >= ev.seg_start); fx = ev.fog | tail; mv = np.flatnonzero(~fx)
        s = ev.sid[mv]; st = np.flatnonzero(np.r_[True, s[1:] != s[:-1]]); L = np.diff(np.r_[st, len(mv)]); g = np.repeat(np.arange(len(st)), L); k = (r.random(len(L)) * np.maximum(L - 1, 1)).astype(int) + 1; k[L < 2] = 0
        x = cue.copy(); x[mv] = cue[mv[st[g] + (np.arange(len(mv)) - st[g] - k[g]) % L[g]]]
        if how == "A1":
            return x
        done = np.zeros(len(mv), bool); cur = np.arange(len(self.ist)); nxt = cur.copy()
        for t in np.unique(self.ityp):
            q = np.flatnonzero(self.ityp == t); p = r.permutation(q); nxt[p] = np.roll(p, -1)
        for _ in range(8):
            cur = nxt[cur]; j = cur[self.inst[mv]]; o = self.off[mv]; w = self.ist[j] + np.minimum(o, self.ilen[j] - 1); good = ~done & (o < self.ilen[j]) & ~fx[w] & (j != self.inst[mv]); x[mv[good]] = cue[w[good]]; done |= good
            if done.all():
                break
        return x


CACHE = {}
TREF = {"tdcsfog": "R-ALIGN", "daphnet": "R-STRAT", "multimodal": "R-ALIGN", "defog": "R-STRAT", "fogstar": "R-CS", "stanford": "R-STRAT", "abc": "R-STRAT"}


class Old:
    def __init__(self, c):
        import json
        a = sys.argv; sys.argv = ["x", "none"]; import devcheck_published as dp; sys.argv = a
        self.p = dp.Pub(c); z = json.load(open(os.path.join(dp.OUT, "references.json"))); self.r = (TREF[c], TREF[c], z[f"{c}|three_windows_6s"], z[f"{c}|single_window_2s"])

    def draw(self, cue, r):
        X = {}
        for k in dict.fromkeys(self.r):
            x = np.zeros(len(cue), bool); x[self.p.w] = self.p.sur(k, cue, r); X[k] = x
        return [X[k] for k in self.r]


VARS = ()


def job(c, g, a, b, ways, vs):
    global VARS
    VARS = vs
    if c not in CACHE:
        CACHE[c] = Cohort(c)
    C = CACHE[c]; ev = C.ev; at = At(ev, ev.es); ok = np.ones(len(ev.es)); per = lambda v: np.bincount(C.ep_p, weights=v * ok, minlength=C.np_); out = []
    for rep in range(a, b):
        r = np.random.default_rng([BASE, COH8.index(c), (GEN + ANT).index(g), rep]); base = None
        if g in ANT:
            base, cue = C.anticipate(r, 0.1 if g == "ANT 10%" else 0.2)
        else:
            cue = C.gen(g, r)
        row = {"obs": np.array([per(credit(ev, at, cue, u).astype(float)) for u in RULES])}
        for v, P in C.P.items():
            S = P.score(cue); row[v] = np.array([per(S[u][1] * P.ok + S[u][0] * ~P.ok) for u in RULES])
        if base is not None:
            t = triggers(ev, base); row["true"] = row["obs"] - np.array([per(credit(ev, at, base, u, t).astype(float)) for u in RULES])
        for w in ways:
            z = np.zeros((4, len(ev.es)))
            for _ in range(NS):
                if w == "OLD":
                    if not hasattr(C, "old"):
                        C.old = Old(c)
                    z += np.array([credit(ev, at, x, u) for u, x in zip(RULES, C.old.draw(cue, r))]); continue
                x = C.moved(cue, r, w); t = triggers(ev, x); z += np.array([credit(ev, at, x, u, t) for u in RULES])
            row[w] = np.array([per(v) for v in z / NS])
        out.append(row)
    return c, g, a, {k: np.stack([o[k] for o in out]) for k in out[0]}


if __name__ == "__main__":
    ways = tuple(w for w in ARGS[0].split(",") if w[0] in "AO"); VARS = tuple(w for w in ARGS[0].split(",") if w[0] in "BCD"); reps, jobs = int(ARGS[1]), int(ARGS[2]); cs = ARGS[3].split(",") if len(ARGS) > 3 else COH8; tag = ARGS[4] if len(ARGS) > 4 else "x"; step = max(reps // 5, 1)
    only = os.environ.get("ONLY"); J = [(c, g, a, min(a + step, reps), ways, VARS) for c in cs for g in GEN + ANT if (only is None or g in only.split(",")) and g != "G-ACT" or c in ("twente", "fogstar") for a in range(0, reps, step)]; t = time.time()
    R = Parallel(n_jobs=jobs)(delayed(job)(*j) for j in J); D = {}
    for c, g, a, o in R:
        for k, v in o.items():
            D.setdefault((c, g, k), []).append((a, v))
    E = {}
    for c in cs:
        ev = full_ev(cohort_meta(c)); f = pd.factorize(ev.subj)[0]; E[f"{c}|episodes"] = np.bincount(f[ev.es], minlength=f.max() + 1)
    np.savez_compressed(os.path.join(OUT, f"val_{tag}.npz"), **{"|".join(k): np.concatenate([x for _, x in sorted(v, key=lambda z: z[0])]) for k, v in D.items()}, **E); print(f"{time.time() - t:.0f} s")
