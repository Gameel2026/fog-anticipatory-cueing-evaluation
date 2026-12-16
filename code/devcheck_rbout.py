import os, time
from devcheck_ctl import ARGS, ROOT, np, pd, m3, Parallel, delayed, cohort_meta, full_ev

OUT = os.path.join(ROOT, "results_devcheck", "twente_rbout"); os.makedirs(OUT, exist_ok=True)
REPS, SURR = 400, 200
EDGES = np.array([1, 2, 3, 4, 6, 8, 12, 16, 32])
GENS = ("G0", "G-ACT", "G-TIME", "G-ANT")


class Bout:
    def __init__(self, ev, act_ref):
        self.ev = ev; loco = np.isin(act_ref, m3.LOCO)
        st = ev.first | np.r_[True, loco[1:] != loco[:-1]]
        self.ist = np.flatnonzero(st); self.inst = np.cumsum(st) - 1; self.off = np.arange(ev.n) - self.ist[self.inst]
        K = ev.back.shape[1]; ok = np.arange(ev.n) - ev.seg_start >= K - 1
        key = np.array([ev.subj.astype(np.int64), act_ref, np.digitize(self.off, EDGES), ok]).T
        gid = np.unique(key, axis=0, return_inverse=True)[1].ravel()
        self.order = np.argsort(gid, kind="stable"); L = np.bincount(gid); gs = np.r_[0, np.cumsum(L)[:-1]]
        rank = np.empty(ev.n, int); rank[self.order] = np.arange(ev.n) - gs[gid[self.order]]
        self.w = ev.es - 1; self.use = ev.has_pre & (ev.es > 0); w = np.maximum(self.w, 0)
        self.r, self.L, self.gs = rank[w], L[gid[w]], gs[gid[w]]
        self.p = np.searchsorted(np.unique(ev.subj), ev.esubj); self.np_ = len(np.unique(ev.subj)); self.K = K

    def flags(self, cue, at):
        ev = self.ev; b = at[:, None] - np.arange(self.K)[None, :]; ok = b >= ev.seg_start[at][:, None]
        return m3.timely_flags(ev, cue[np.maximum(b, 0)] & ok) & self.use

    def draw(self, rng):
        u = rng.random(self.np_)[self.p]; k = (u * np.maximum(self.L - 1, 1)).astype(int) + 1
        k[self.L < 2] = 0
        return self.order[self.gs + (self.r + k) % self.L]

    def test(self, cue, n, rng):
        E = len(self.ev.es); bk = np.where(self.ev.back >= 0, cue[np.maximum(self.ev.back, 0)], False)
        o = 100 * m3.timely_flags(self.ev, bk).sum() / E
        v = np.array([100 * self.flags(cue, self.draw(rng)).sum() / E for _ in range(n)])
        return o, float(v.mean()), float(np.quantile(v, 0.95)), (1 + int((v >= o - 1e-12).sum())) / (1 + n)


def setup():
    meta = cohort_meta("twente"); ev = full_ev(meta); return meta, ev, Bout(ev, meta["act_ref"].to_numpy())


def gtime(ev, B):
    off = np.minimum(B.off, 239); s = pd.factorize(ev.subj)[0]; P = s.max() + 1; on = np.zeros(ev.n, bool); on[ev.es] = True
    W, O = np.zeros((P, 240)), np.zeros((P, 240)); np.add.at(W, (s, off), 1); np.add.at(O, (s, off), on)
    hz = ((O.sum(0) - O + 0.5) / (W.sum(0) - W + 1))[s, np.minimum(off + 4, 239)]

    def gen(c, rng):
        a = np.flatnonzero(rng.random(ev.n) < np.minimum(1, c * hz)); e = np.minimum(a + rng.geometric(1 / 6.0, len(a)), ev.seg_start[a] + ev.seg_len[a])
        d = np.zeros(ev.n + 1, int); np.add.at(d, a, 1); np.add.at(d, e, -1)
        return np.cumsum(d)[:-1] > 0
    lo, hi = 0.01, 200.0; rng = np.random.default_rng(777)
    for _ in range(30):
        c = np.sqrt(lo * hi); lo, hi = (c, hi) if gen(c, rng).mean() < 0.30 else (lo, c)
    return lambda r: gen(c, r)


def part(g, lo, hi):
    f = os.path.join(OUT, f"{g}_{lo}.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    meta, ev, B = setup(); act = meta["act"].to_numpy(); gt = gtime(ev, B) if g == "G-TIME" else None; rows = []
    for rep in range(lo, hi):
        rng = np.random.default_rng([20261213, GENS.index(g), rep])
        cue = {"G0": lambda: m3.gen_G0(ev, rng), "G-ACT": lambda: m3.gen_GACT(ev, act, rng), "G-ANT": lambda: m3.gen_GANT(ev, rng), "G-TIME": lambda: gt(rng)}[g]()
        o, mu, q, p = B.test(cue, SURR, rng); rows.append({"generator": g, "rep": rep, "observed": o, "chance": mu, "p": p, "cue_on": 100 * cue.mean()})
    d = pd.DataFrame(rows); d.to_csv(f, index=False); print(time.strftime("%H:%M:%S"), g, lo, "done", flush=True)
    return d


if __name__ == "__main__":
    assert m3.TIMELY_MERGED
    meta, ev, B = setup()
    if ARGS and ARGS[0] == "check":
        cue = m3.gen_G0(ev, np.random.default_rng(0)); bk = np.where(ev.back >= 0, cue[np.maximum(ev.back, 0)], False)
        print("zero shift equals the observed rule:", np.array_equal(B.flags(cue, np.maximum(B.w, 0)), m3.timely_flags(ev, bk)), "| onsets with history", int(B.use.sum()), "of", len(ev.es))
        at = B.draw(np.random.default_rng(1)); w = B.w; a = meta["act_ref"].to_numpy()
        print("same patient, activity, bin:", (ev.subj[at] == ev.subj[w]).all(), (a[at] == a[w]).all(), (np.digitize(B.off[at], EDGES) == np.digitize(B.off[w], EDGES)).all())
        print("stratum size quartiles", np.quantile(B.L[B.use], [0, .05, .25, .5, .75]), "alone", int((B.L[B.use] < 2).sum()), "| locomotion bouts", int(np.isin(a[B.ist], m3.LOCO).sum()), "| time since bout start at onset, s", np.quantile(B.off[w][B.use] / 2, [.1, .25, .5, .75, .9]))
        t = time.time(); print(B.test(cue, SURR, np.random.default_rng(2)), round(time.time() - t, 2), "s per test")
    else:
        D = pd.concat(Parallel(n_jobs=int(os.environ.get("JOBS", "1")))(delayed(part)(g, i, i + 100) for g in GENS for i in range(0, REPS, 100)))
        D.to_csv(os.path.join(OUT, "rbout_raw_pvalues.csv"), index=False)
        print(D.assign(rej=D.p <= 0.05).groupby("generator")[["rej", "observed", "chance", "cue_on"]].mean().round(4).to_string(), "\ntolerance", 0.05 + 2 * np.sqrt(0.05 * 0.95 / REPS))
