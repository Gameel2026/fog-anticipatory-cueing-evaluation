import os, sys, time, json
MODE = sys.argv[1]; EXTRA = sys.argv[2:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import mx4_reeval as m4
import devcheck_inflation as di
import devcheck_bca as bc
from devcheck_ctl import m3, cohort_meta, full_ev, load_cues, Parallel, delayed

COH = ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc"); SEEDS = (42, 1, 2, 3, 4); REFS = ("R-CS", "R-J4", "R-STRAT", "R-ALIGN")
OUT = os.path.join("results_devcheck", "published_rules"); os.makedirs(OUT, exist_ok=True)
REPS, SUR, RUN, REFR, Z1, TOL = 400, 200, 3, 5, 13, 0.05 + 2 * np.sqrt(0.05 * 0.95 / 400)
RULES = ("three_windows_6s", "single_window_2s")


class Pub:
    def __init__(self, c):
        self.c = c; meta = cohort_meta(c); ev = self.ev = full_ev(meta); self.el = meta["element"].to_numpy(); self.act = meta["act"].to_numpy()
        self.refs = m4.FastRefs(ev, meta["act_ref"].to_numpy(), self.el); r = self.refs; b = r.base
        last = np.zeros(ev.n, int); np.maximum.at(last, ev.seg_start[ev.es], ev.ee); keep = np.arange(ev.n) < last[ev.seg_start]
        self.w = np.flatnonzero(keep); w = self.w; self.map = np.full(ev.n + 1, -1); self.map[w] = np.arange(len(w))
        r.pos_n, r.start_n, r.len_n, r.seg_n, r.g_n, r.rank_n = b.pos[w], ev.seg_start[w], ev.seg_len[w], b.seg_of[w], b.gid[w], b.rank[w]
        el = self.el; st = ev.first | np.r_[True, el[1:] != el[:-1]]; self.ist = np.flatnonzero(st); self.inst = np.cumsum(st) - 1
        r.al["inst_n"], r.al["off_n"] = self.inst[w], (np.arange(ev.n) - self.ist[self.inst])[w]
        lo = np.maximum(ev.ea, ev.pe); self.hi = self.map[ev.es] - 1; g = lambda k: np.minimum(self.map[np.maximum(ev.es - k, lo)], self.hi)
        self.z1, self.z2, self.on, self.off = g(Z1), g(5), self.map[ev.es], self.map[ev.ee - 1] + 1; self.sid = ev.sid[w]
        self.ok2 = np.r_[False, self.sid[1:] == self.sid[:-1]]; self.ok3 = self.ok2 & np.r_[False, self.ok2[:-1]]
        self.subj, self.es_s = np.unique(ev.subj, return_inverse=True)[0], np.searchsorted(np.unique(ev.subj), ev.subj[ev.es])

    def triggers(self, x):
        raw = x & np.r_[False, x[:-1]] & np.r_[False, False, x[:-2]] & self.ok3; t = np.flatnonzero(raw)
        if len(t) == 0:
            return raw
        new = np.r_[True, (np.diff(t) > 1) | (self.sid[t[1:]] != self.sid[t[:-1]])]; k = np.flatnonzero(new); s, e = t[k], t[np.r_[k[1:] - 1, len(t) - 1]]
        near = np.r_[False, (s[1:] - e[:-1] < REFR) & (self.sid[s[1:]] == self.sid[e[:-1]])]; phi = np.zeros(len(s), int)
        for _ in range(200):
            lastk = np.where(e - s >= phi, s + phi + (e - s - phi) // REFR * REFR, -10 ** 9)
            q = np.where(near, np.maximum(np.r_[-10 ** 9, lastk[:-1]] + REFR - s, 0), 0)
            if np.array_equal(q, phi):
                break
            phi = q
        else:
            raise RuntimeError("refractory step did not settle")
        o = t - np.repeat(s + phi, np.diff(np.r_[k, len(t)])); out = np.zeros(len(x), bool); out[t[(o >= 0) & (o % REFR == 0)]] = True
        return out

    def credit(self, x, full=False):
        tr = self.triggers(x); a, b = np.r_[0, np.cumsum(tr)], np.r_[0, np.cumsum(x)]
        r1, r2 = a[self.hi] - a[self.z1] > 0, b[self.hi] - b[self.z2] > 0
        return (r1, r2, a[self.off] - a[self.z1] > 0) if full else (r1, r2)

    def sur(self, name, cue, rng):
        return self.refs.surrogate_values(name, cue, rng)


def slow_triggers(p, x):
    out, last = np.zeros(len(x), bool), -10 ** 9
    for i in range(2, len(x)):
        if p.sid[i] != p.sid[i - 1]:
            last = -10 ** 9
        if x[i] and x[i - 1] and x[i - 2] and p.sid[i] == p.sid[i - 2] and i - last >= REFR:
            out[i] = True; last = i
    return out


def slow_credit(p, cue):
    ev = p.ev; T, last, prev = set(), -10 ** 9, -1
    for i in range(ev.n):
        if ev.sid[i] != prev:
            last, prev = -10 ** 9, ev.sid[i]
        if i - ev.seg_start[i] >= 2 and cue[i] and cue[i - 1] and cue[i - 2] and i - last >= REFR:
            T.add(i); last = i
    r1 = [any(i in T for i in range(max(s - 13, a, q), s - 1)) for s, a, q in zip(ev.es, ev.ea, ev.pe)]
    r2 = [any(cue[i] for i in range(max(s - 5, a, q), s - 1)) for s, a, q in zip(ev.es, ev.ea, ev.pe)]
    return np.array(r1), np.array(r2)


def gens(p):
    ev, el = p.ev, p.el; off = np.minimum(np.arange(ev.n) - p.ist[p.inst], 239); subj = pd.factorize(ev.subj)[0]; P = subj.max() + 1
    on = np.zeros(ev.n, bool); on[ev.es] = True; W, O = np.zeros((P, 240)), np.zeros((P, 240)); np.add.at(W, (subj, off), 1); np.add.at(O, (subj, off), on)
    hz = ((O.sum(0) - O + 0.5) / (W.sum(0) - W + 1))[subj, np.minimum(off + 4, 239)]

    def spans(s, lens):
        e = np.minimum(s + lens, ev.seg_start[s] + ev.seg_len[s]); d = np.zeros(ev.n + 1, int); np.add.at(d, s, 1); np.add.at(d, e, -1)
        return np.cumsum(d)[:-1] > 0

    def gtime(rng, c=None):
        s = np.flatnonzero(rng.random(ev.n) < np.minimum(1, (c or C) * hz)); return spans(s, rng.geometric(1 / 6.0, len(s)))
    lo, hi, r0 = 0.01, 200.0, np.random.default_rng(777)
    for _ in range(30):
        C = np.sqrt(lo * hi); lo, hi = (C, hi) if gtime(r0, C).mean() < 0.30 else (lo, C)

    def gdet(rng):
        x = m3.markov(ev.n, rng, rng.uniform(0.1, 0.3))
        for s, e in zip(ev.es, ev.ee):
            x[min(s + rng.integers(0, 3), e - 1):e] = True
        return x
    G = {"G0": lambda r: m3.gen_G0(ev, r), "G-TASK": lambda r: m4.gen_gtask(ev, el, r), "G-TIME": gtime, "G-ANT": lambda r: m3.gen_GANT(ev, r), "G-DET": gdet}
    if p.c == "fogstar":
        G["G-ACT"] = lambda r: m3.gen_GACT(ev, p.act, r)
    return G


CACHE = {}


def chunk(c, g, a, b):
    if c not in CACHE:
        p = Pub(c); CACHE[c] = (p, gens(p))
    p, G = CACHE[c]; rows = []; gi = sorted(G).index(g)
    for rep in range(a, b):
        rng = np.random.default_rng([20261223, COH.index(c), gi, rep]); cue = G[g](rng); obs = [v.sum() for v in p.credit(cue[p.w])]
        for r in REFS:
            N = np.array([[v.sum() for v in p.credit(p.sur(r, cue, rng))] for _ in range(SUR)])
            rows += [{"cohort": c, "generator": g, "rep": rep, "reference": r, "rule": RULES[i], "observed": 100 * obs[i] / len(p.ev.es), "chance": 100 * N[:, i].mean() / len(p.ev.es), "p": (1 + (N[:, i] >= obs[i]).sum()) / (1 + SUR)} for i in range(2)]
    return rows


def check():
    for c in EXTRA or ("fogstar", "multimodal", "daphnet"):
        p = Pub(c); G = gens(p); rng = np.random.default_rng(5); n = 0
        for g in G:
            for _ in range(2):
                cue = G[g](rng); f, s = p.credit(cue[p.w]), slow_credit(p, cue); assert all(np.array_equal(a, b) for a, b in zip(f, s)), (c, g); n += 1
            x = p.sur("R-CS", cue, rng); assert np.array_equal(p.triggers(x), slow_triggers(p, x)); full = p.refs.base.shifted(cue, np.random.default_rng(9)); assert np.array_equal(full[p.w], p.sur("R-CS", cue, np.random.default_rng(9)))
        t0 = time.time(); [p.credit(p.sur(r, cue, rng)) for r in REFS for _ in range(50)]
        print(c, "fast = slow in", n, "cues; ms per surrogate", round(1000 * (time.time() - t0) / 200, 2), "; windows used", len(p.w), "of", p.ev.n, "; rate", {g: round(float(G[g](rng).mean()), 2) for g in G}, flush=True)


def validate():
    step, jobs, tasks = 25, int(EXTRA[0]) if EXTRA else 6, []
    for c in ("defog", "tdcsfog", "daphnet", "multimodal", "abc", "fogstar", "stanford"):
        f = os.path.join(OUT, f"validation_raw_{c}.csv")
        if os.path.exists(f):
            continue
        gl = ["G0", "G-TASK", "G-TIME", "G-ANT", "G-DET"] + (["G-ACT"] if c == "fogstar" else []); t0 = time.time()
        R = Parallel(n_jobs=jobs)(delayed(chunk)(c, g, a, a + step) for g in gl for a in range(0, 100 if g == "G-DET" else REPS, step))
        pd.DataFrame([x for r in R for x in r]).to_csv(f, index=False); print(time.strftime("%H:%M:%S"), c, f"{(time.time() - t0) / 60:.1f} min", flush=True)


def select():
    D = pd.concat([pd.read_csv(os.path.join(OUT, f"validation_raw_{c}.csv")) for c in COH], ignore_index=True); D["rej"] = D.p <= 0.05; D["diff"] = D.observed - D.chance
    R = D.groupby(["cohort", "rule", "reference", "generator"]).rej.mean().unstack(); B = D.groupby(["cohort", "rule", "reference", "generator"])["diff"].mean().unstack()
    nul = ["G0", "G-TASK", "G-TIME"]; R["eligible"] = (R[nul] <= TOL).all(axis=1) & ~(R["G-ACT"] > TOL); R["detector: observed - chance"] = B["G-DET"]; R["anticipating: observed - chance"] = B["G-ANT"]; R = R.reset_index()
    P = {}
    for (c, u), g in R.groupby(["cohort", "rule"]):
        e = g[g.eligible].assign(tie=lambda x: (x.reference == "R-STRAT").astype(int)).sort_values(["G-ANT", "tie"], ascending=False); P[f"{c}|{u}"] = e.iloc[0].reference if len(e) else None
    R["selected"] = [P[f"{c}|{u}"] == r for c, u, r in zip(R.cohort, R.rule, R.reference)]; R.to_csv(os.path.join(OUT, "validation.csv"), index=False); json.dump(P, open(os.path.join(OUT, "references.json"), "w"), indent=1)
    pd.set_option("display.width", 250); print(R.round(3).to_string(index=False)); print(json.dumps(P, indent=0))


def score_one(c, s, n, P):
    if c not in CACHE:
        CACHE[c] = (Pub(c), None)
    p = CACHE[c][0]; cue = load_cues(c, s, n)[("burden", "primary")]; o = p.credit(cue[p.w], True); K = len(p.subj); cnt = lambda v: np.bincount(p.es_s, weights=v.astype(float), minlength=K)
    N = {r: [] for r in {P[f"{c}|{u}"] for u in RULES} - {None}}; rng = np.random.default_rng([s, 9100])
    for r in N:
        for _ in range(1000):
            v = p.credit(p.sur(r, cue, rng)); N[r].append([cnt(v[0]), cnt(v[1])])
        N[r] = np.array(N[r])
    rows = []
    for i, u in enumerate(RULES):
        r = P[f"{c}|{u}"]; x = cnt(o[i]); nn = N[r][:, i] if r else None
        rows.append(pd.DataFrame({"cohort": c, "seed": s, "controller": di.CTL[n], "rule": u, "reference": r, "subject": p.subj, "episodes": cnt(np.ones(len(p.ev.es))), "credited": x, "chance": nn.mean(0) if r else np.nan, "identified": cnt(o[2]) if i == 0 else np.nan,
                                  "p": (1 + (nn.sum(1) >= x.sum()).sum()) / 1001 if r else np.nan}))
    return pd.concat(rows)


def score():
    P = json.load(open(os.path.join(OUT, "references.json"))); R = Parallel(n_jobs=6)(delayed(score_one)(c, s, n, P) for c in COH for s in SEEDS for n in di.CTL)
    pd.concat(R, ignore_index=True).to_csv(os.path.join(OUT, "scores_by_participant.csv"), index=False); print("saved")


{"check": check, "validate": validate, "select": select, "score": score}.get(MODE, lambda: None)()
