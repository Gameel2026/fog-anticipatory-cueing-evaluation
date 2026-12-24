import os, sys, json, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, scipy.sparse as sp, pandas as pd
import devcheck_replication as dr
import devcheck_newvalues as nv
from devcheck_newref import Pseudo, VAR, At, activity, element, credit, triggers, design, RULES, REGMAX, PRE
from devcheck_ctl import m3, cohort_meta, full_ev, load_cues, cue_path, OUTC, Parallel, delayed
from devcheck_onset import shifted_labels
import devcheck_fixgap as fg

OUT = os.path.join("results_devcheck", "newref", "refit"); SEEDS = nv.SEEDS; COH = nv.COH; SHORT = nv.SHORT


class Refit:
    def __init__(self, ev, el, act, **kw):
        self.ev = ev; self.p = p = Pseudo(ev, el, act=act, **kw); si = np.unique(ev.subj, return_inverse=True)[1]; self.ns = ns = si.max() + 1; self.e = si[ev.es]; q = np.unique(np.asarray(el), return_inverse=True)[1]; n = ev.n; idx = np.arange(n); u = p.ctrl.es
        st = ev.first | np.r_[True, q[1:] != q[:-1]]; ist = np.flatnonzero(st); A = At(ev, idx); lo = np.maximum(A.ea, A.pe); prev = np.maximum(idx - 1, ev.seg_start); X, pen = design(ev, q, idx - ist[np.cumsum(st) - 1][prev], idx - lo, A.pe >= 0, act, kw["lam"], kw["share"])
        nl = ns + len(np.unique(ev.sid)); nx = X.shape[1]; k1 = self.first_local(ev, q, act, kw["share"]); loc = np.zeros(nx, bool); loc[k1:k1 + nl] = True; Xc, Z, pc, pz = X[:, ~loc].tocsr(), X[:, loc].tocsr(), pen[~loc], pen[loc]
        P = u[p.pos]; o = np.argsort(si[P], kind="stable"); self.o, P = o, P[o]; g = si[P]; self.pc, m = pc, len(pc); D = (X[ev.es] - p.W @ X[u]).tocsr(); D = sp.diags((p.tier >= 0).astype(float)) @ D; Dc, Dz = np.asarray(D[:, ~loc].todense()), D[:, loc].tocsr()
        self.T = np.zeros((m, len(P))); self.A = np.zeros((ns, m, m)); self.V = np.zeros((len(ev.es), len(P)), np.float32); self.h = np.zeros((len(ev.es), m)); self.lim = np.searchsorted(g, np.arange(ns + 1))
        for s in range(ns):
            a, b = self.lim[s], self.lim[s + 1]
            if a == b:
                continue
            w = P[a:b]; c = np.unique(Z[w].indices); z, x = np.asarray(Z[w][:, c].todense()), np.asarray(Xc[w].todense()); L = np.linalg.solve(z.T @ z + np.diag(pz[c]), z.T); r = x - z @ (L @ x); self.T[:, a:b] = r.T; self.A[s] = x.T @ r; k = np.flatnonzero(self.e == s)
            if len(k):
                dz = np.asarray(Dz[k][:, c].todense()); self.V[k, a:b] = dz @ L; self.h[k] = Dc[k] - dz @ (L @ x)
        self.V = sp.csr_matrix(self.V); self.G = sp.csr_matrix((np.ones(len(self.e)), (self.e, np.arange(len(self.e)))), shape=(ns, len(self.e))); self.H = np.asarray(self.G @ self.h); self.ep = np.bincount(self.e, minlength=ns).astype(float); self.pool = P

    @staticmethod
    def first_local(ev, q, act, share):
        return 14 + 14 + 14 + len(np.unique(q[np.maximum(np.arange(ev.n) - 1, ev.seg_start)]))

    def parts(self, y, obs, G=None):
        G = self.G if G is None else G; v = y[self.p.pos][self.o]; k = self.p.W @ y + self.V @ v; k = np.where(self.p.ok, k, obs); T = self.T * v; c = np.concatenate([np.zeros((len(T), 1)), np.cumsum(T, axis=1)], axis=1); b = (c[:, self.lim[1:]] - c[:, self.lim[:-1]]).T
        return np.column_stack([G @ obs, G @ k, b])

    def const(self):
        return {"A": self.A, "H": self.H, "pc": self.pc, "ep": self.ep}


def make(c, d=0, var="D3"):
    meta = cohort_meta(c); ev = full_ev(meta) if d == 0 else m3.Ev(meta, shifted_labels(meta, d), np.arange(len(meta))); kw = {k: v for k, v in VAR[var].items()}; return Refit(ev, element(meta), activity(c, meta), **kw), ev


def cstar(c, sd):
    return float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])


def base(c, only=None):
    fs = [os.path.join(OUT, f"{c}_seed{s}.npz") for s in SEEDS]
    if all(os.path.exists(f) for f in fs):
        return
    t0 = time.time(); R, ev = make(c); np.savez(os.path.join(OUT, f"{c}_const.npz"), **R.const())
    for sd, f in zip(SEEDS, fs):
        out = {}; old = np.load(os.path.join("results_devcheck", "newref", "cues", f"{c}_seed{sd}.npz")); worst = 0
        for n in list(SHORT) + nv.EXTRA:
            if not os.path.exists(cue_path(c, sd, n)):
                continue
            for (v, k), cue in load_cues(c, sd, n).items():
                cue = np.asarray(cue, bool); t = triggers(ev, cue); key = f"{n}|{v}|{k}"
                for u in RULES if n in SHORT else ("timely",):
                    ob = credit(ev, R.p.at, cue, u, t).astype(float); z = R.parts(credit(ev, R.p.ctrl, cue, u, t).astype(float), ob); out[f"{key}|{u}"] = z.astype(np.float32)
                    if f"{key}|{u}|null" in old and (k == "primary" or k == "0.10"):
                        be = np.linalg.solve(R.A.sum(0) + np.diag(R.pc), z[:, 2:].sum(0)); worst = max(worst, np.abs(z[:, 1] + R.H @ be - np.bincount(R.e, weights=old[f"{key}|{u}|null"].astype(float), minlength=R.ns)).max())
        np.savez(f, **out); print(c, sd, f"{time.time() - t0:.0f} s", "largest difference from the stored chance", f"{worst:.1e}", len(out), flush=True)


def shifts(c, d):
    f = os.path.join(OUT, f"{c}_shift{d}.npz")
    if os.path.exists(f):
        return
    R, ev = make(c, d); out = R.const()
    for sd in SEEDS:
        for n, s in SHORT.items():
            q = load_cues(c, sd, n); z = 0
            for k, w in nv.mixed(q, cstar(c, sd)):
                x = np.asarray(q[k], bool); z = z + w * R.parts(credit(ev, R.p.ctrl, x, "timely").astype(float), credit(ev, R.p.at, x, "timely").astype(float))
            out[f"{sd}|{s}"] = z
    np.savez(f, **out)


def gaps(c):
    f = os.path.join(OUT, f"{c}_gap.npz")
    if os.path.exists(f):
        return
    R, ev = make(c); out = R.const()
    for a in (R.p.at, R.p.ctrl):
        b = a.es[:, None] - 1 - np.arange(m3.PRE_W + 6)[None, :]; a.back = np.where(b >= a.ea[:, None], b, -1)
    fl = lambda a, v, g: fg.onset_flags(a, np.where(a.back >= 0, v[np.maximum(a.back, 0)], False), g).astype(float)
    for sd in SEEDS:
        for n, s in SHORT.items():
            q = load_cues(c, sd, n)
            for g, gw in fg.GAPS.items():
                z = 0
                for k, w in nv.mixed(q, cstar(c, sd)):
                    x = np.asarray(q[k], bool); z = z + w * R.parts(fl(R.p.ctrl, x, gw), fl(R.p.at, x, gw))
                out[f"{sd}|{s}|{g}"] = z
    np.savez(f, **out)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if AR[0] == "test":
        for c in ("fogstar", "daphnet"):
            R, ev = make(c); rng = np.random.default_rng(1); y = rng.random(len(R.p.ctrl.es)) < 0.3; o = (rng.random(len(ev.es)) < 0.5).astype(float); z = R.parts(y.astype(float), o); be = np.linalg.solve(R.A.sum(0) + np.diag(R.pc), z[:, 2:].sum(0)); print(c, "full sample", np.abs(z[:, 1] + R.H @ be - np.bincount(R.e, weights=R.p.chance(y.astype(float)), minlength=R.ns)).max())
            meta = cohort_meta(c); s = np.unique(ev.subj); w = rng.multinomial(len(s), np.ones(len(s)) / len(s)); rows, ids, sg = [], [], []; k = 0
            for a, m in zip(s, w):
                for j in range(m):
                    i = np.flatnonzero(ev.subj == a); rows.append(i); ids.append(np.full(len(i), k)); sg.append(ev.sid[i] + k * 10 ** 5); k += 1
            np.savez(os.path.join(OUT, f"test_{c}.npz"), w=w); r, ids, sg = map(np.concatenate, (rows, ids, sg)); posn = -np.ones(ev.n, int)
            el = np.unique(np.asarray(element(meta)), return_inverse=True)[1]; act = activity(c, meta); X = []; idx = np.arange(ev.n); st = ev.first | np.r_[True, el[1:] != el[:-1]]; ist = np.flatnonzero(st); A = At(ev, idx); lo = np.maximum(A.ea, A.pe); prev = np.maximum(idx - 1, ev.seg_start); Xf, pen = design(ev, el, idx - ist[np.cumsum(st) - 1][prev], idx - lo, A.pe >= 0, act, 2.0, True)
            nl = R.ns + len(np.unique(ev.sid)); k1 = R.first_local(ev, el, act, True); loc = np.zeros(Xf.shape[1], bool); loc[k1:k1 + nl] = True; Xc = np.asarray(Xf[:, ~loc].todense()); pc = pen[~loc]; u = R.p.ctrl.es; P = np.sort(R.pool); full = np.zeros(ev.n); full[u] = y; tot = np.zeros(0); C, S2, Y, own = [], [], [], []
            k = 0; segc = 0; blocks = []
            for a, m in zip(range(len(s)), w):
                for j in range(m):
                    i = P[ev.subj[P] == s[a]]; sgi = np.unique(ev.sid[ev.subj == s[a]], return_inverse=False); blocks.append((a, i, sgi))
            nseg = sum(len(b[2]) for b in blocks); M = np.zeros((sum(len(b[1]) for b in blocks), len(pc) + len(blocks) + nseg)); yy = np.zeros(len(M)); r0 = 0; s0 = len(pc) + len(blocks); q = []
            for b, (a, i, sgi) in enumerate(blocks):
                M[r0:r0 + len(i), :len(pc)] = Xc[i]; M[r0:r0 + len(i), len(pc) + b] = 1; M[np.arange(r0, r0 + len(i)), s0 + np.searchsorted(sgi, ev.sid[i])] = 1; yy[r0:r0 + len(i)] = full[i]; q.append(s0); r0 += len(i); s0 += len(sgi)
            be2 = np.linalg.solve(M.T @ M + np.diag(np.r_[pc, np.ones(len(blocks)), np.full(nseg, 2.0)]), M.T @ yy); tot = 0.0
            def xb(b, i):
                a, _, sgi = blocks[b]; return Xc[i] @ be2[:len(pc)] + be2[len(pc) + b] + be2[q[b] + np.searchsorted(sgi, ev.sid[i])]
            for b, (a, _, _) in enumerate(blocks):
                for t in np.flatnonzero(R.e == a):
                    if R.p.tier[t] < 0:
                        tot += 0 if R.p.ok[t] else o[t]; continue
                    cc = u[R.p.W[t].indices]; tot += full[cc].mean() + xb(b, ev.es[t:t + 1])[0] - xb(b, cc).mean()
            be = np.linalg.solve(np.tensordot(w.astype(float), R.A, 1) + np.diag(R.pc), w @ z[:, 2:]); print(c, "one resample: refit from the raw rows", round(tot, 8), "fast", round(float(w @ (z[:, 1] + R.H @ be)), 8))
    else:
        J = [delayed(base)(c) for c in COH] + [delayed(shifts)(c, d) for c in COH for d in (-2, -1, 0, 1, 2)] + [delayed(gaps)(c) for c in COH]; Parallel(n_jobs=int(AR[1]))(J); print("done")
