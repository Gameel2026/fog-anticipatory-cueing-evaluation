"""Sensitivity of the matched reference to its calipers, stored cues of five seeds, no training. Usage: devcheck_v22match.py run COHORT | sum     (sum: WEIGHT=cohorts for equal weight per cohort)
main: calipers of the paper; strict: onsets matched at the first step only; double: position and elapsed-time tolerances doubled; level: movement level 8 to 5 s before the onset matched as well."""
import os, sys, pickle, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import devcheck_newref as nr
import devcheck_refit as rf
OUT = os.path.join("results_devcheck", "v22"); os.makedirs(OUT, exist_ok=True); FIVE = ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar"); SEEDS = (42, 1, 2, 3, 4); LEVEL = {}; KINDS = ("main", "strict", "within 20 s", "double", "level", "double, strict onsets", "level, strict onsets")


def movement(c, ev):
    """Tertile, within the participant, of the root mean square of the filtered acceleration 8 to 5 s before each window (3: no signal that early)."""
    import mx4_reeval as m4
    meta, sig, info = m4.build(c); meta = meta.reset_index(drop=True); assert len(meta) == ev.n; w = info["fs"] // 2; n = ev.n; r = np.zeros(n); s = np.zeros(n); m = np.zeros(n); pos = meta["pos"].to_numpy()
    for k, i in meta.groupby(["subject", "seg"], sort=False).indices.items():
        x = np.asarray(sig[k], float)[:, :3]; r[i] = (x[:len(x) // w * w].reshape(-1, w, 3) ** 2).sum(2).mean(1)[pos[i]]
    for b in range(11, 17):
        i = np.arange(n) - b; q = i >= ev.seg_start; s[q] += r[i[q]]; m[q] += 1
    v = np.where(m > 0, np.sqrt(s / np.maximum(m, 1)), np.nan); g = np.full(n, 3)
    for p in np.unique(ev.subj):
        i = np.flatnonzero((ev.subj == p) & (m > 0) & ~ev.fog); lim = np.quantile(v[i], [1 / 3, 2 / 3]); j = np.flatnonzero((ev.subj == p) & (m > 0)); g[j] = np.searchsorted(lim, v[j])
    return g


class Varied(nr.Pseudo):
    kind = "main"

    def match(self, s):
        if self.kind == "main":
            return super().match(s)
        f = 2 if self.kind == "double" else 1; c0 = self.by[self.ev.subj[s]]; a = self.since[s]; Z = nr.Z1
        if a == 0 or len(c0) == 0:
            return c0[:0], -2 if a == 0 else -1
        c = c0[(self.since[c0] == a) if a <= Z else (np.abs(self.since[c0] - a) <= 4 * f) if a <= 40 else self.since[c0] > 40]
        if a <= 40:
            c = c[self.prv[c] == self.prv[s]]
        fl, e, d = self.fs[c], self.e1[c] == self.e1[s], np.abs(self.off[c] - self.off[s]); q, k = c[:0], -1; J = len(self.steps); L = [LEVEL["g"][c] == LEVEL["g"][s], np.ones(len(c), bool)] if self.kind == "level" else [np.ones(len(c), bool)]
        for r, l in enumerate(L):
            for j, (g, te, tol) in enumerate(self.steps):
                m = l & (fl | (not g)) & (e | (not te)) & (True if tol is None else d <= tol)
                if m.sum() >= self.minc:
                    q, k = c[m], j + 100 * r; break
            if k != -1:
                break
        if k == -1:
            r = c0[(np.abs(self.since[c0] - a) <= 2 * f) if a <= Z else (np.abs(self.since[c0] - a) <= 10 * f) if a <= 40 else self.since[c0] > 20]
            for hh in (True, False):
                w = r[(self.prv[r] == self.prv[s]) | (a > 40)] if hh else r
                if len(w):
                    q, k = w, 200 + J + (not hh); break
        return (q if len(q) <= nr.CAP else q[np.linspace(0, len(q) - 1, nr.CAP).astype(int)]), k


def run(c):
    from devcheck_v20score import points, CUES, CTL; from devcheck_v21parts import RU
    rf.Pseudo = Varied; t0 = time.time(); ev = rf.full_ev(rf.cohort_meta(c)); LEVEL["g"] = movement(c, ev)
    for kind in ("main", "double", "level"):
        Varied.kind = kind; nr.VAR["double"] = dict(nr.VAR["D3"], cal=(8, 20, 80, None)); R, ev = rf.make(c, var="double" if kind == "double" else "D3"); T = R.p.tier
        sets = {kind: np.ones(len(T), bool)}
        if kind == "main":
            first = T; sets["strict"] = T == 0; sets["within 20 s"] = (T >= 0) & (T <= 2)
        else:
            sets[kind + ", strict onsets"] = first == 0
        G = {k: R.G.multiply(m.astype(float)[None, :]).tocsr() for k, m in sets.items()}; out = {k: {"A": R.A, "H": np.asarray(g @ R.h), "pc": R.pc, "ep": np.asarray(g.sum(1)).ravel()} for k, g in G.items()}
        for sd in SEEDS:
            Q = {k: np.unpackbits(b, count=n).astype(bool) for k, (b, n) in pickle.load(open(os.path.join(CUES, f"{c}_seed{sd}.pkl"), "rb")).items()}; P = points(Q, rf.cstar(c, sd)); M = {}
            for n in CTL:
                for p in ("own", "eq"):
                    for u in RU:
                        z = {k: 0 for k in sets}
                        for key, w in P[n, "main", p][0]:
                            if w == 0: continue
                            if (key, u) not in M:
                                q = Q[key]; t = nr.triggers(ev, q) if u == RU[0] else None; y, o = nr.credit(ev, R.p.ctrl, q, u, t).astype(float), nr.credit(ev, R.p.at, q, u, t).astype(float); M[key, u] = {k: R.parts(y, o, g) for k, g in G.items()}
                            for k in sets: z[k] = z[k] + w * M[key, u][k]
                        for k in sets: out[k][f"{n}|{p}|{u}"] = out[k].get(f"{n}|{p}|{u}", 0) + z[k] / len(SEEDS)
        for k in sets:
            np.savez(os.path.join(OUT, f"match_{c}_{k}.npz"), tier=T, **out[k])
        u, v = np.unique(T, return_counts=True); print(c, kind, f"{time.time() - t0:.0f} s", dict(zip(u.tolist(), v.tolist())), flush=True)


def total():
    import devcheck_v19lib as lib; from devcheck_v21main import divide
    R, W = [], []; Z = {(c, k): dict(np.load(os.path.join(OUT, f"match_{c}_{k}.npz"))) for c in FIVE for k in KINDS}; C = {"H": {"H": 1}, "HGB-D": {"HGB-D": 1}, "A": {"A": 1}, "D*": {"D*": 1}, "H - HGB-D": {"H": 1, "HGB-D": -1}}
    for (c, k), z in Z.items(): lib._c[c, "v22" + k] = {a: z[a] for a in ("A", "H", "pc", "ep")}
    for c in FIVE:
        T, L, D = (Z[c, k]["tier"] for k in ("main", "level", "double")); n = len(T); W.append({"cohort": c, "episodes": n, "nothing before the onset": (T == -2).sum(), "first step": (T == 0).sum(), "widened": ((T > 0) | (T == -1)).sum(), "first step, doubled": (D == 0).sum(), "movement level dropped": ((L >= 100) | (L == -1)).sum()})
    W = pd.DataFrame(W); e = W.episodes - W["nothing before the onset"]
    for a, b in (("first step", "first step %"), ("widened", "widened %"), ("movement level dropped", "level dropped %")): W[b] = 100 * W[a] / e
    W.to_csv(os.path.join(OUT, "matching_steps.csv"), index=False); print(W.round(1).to_string(index=False))
    ONLY = ("five", "three", "home", "tdcsfog, daphnet and home") if not AR[1:] else AR[1:]
    for s, cl in (("five", FIVE), ("three", FIVE[:3]), ("home", ("defog",)), ("tdcsfog, daphnet and home", ("tdcsfog", "daphnet", "defog")), ("tdcsfog", ("tdcsfog",)), ("daphnet", ("daphnet",)), ("multimodal", ("multimodal",)), ("fogstar", ("fogstar",))):
        if s not in ONLY: continue
        for k in KINDS:
            P = lib.Pool(cl, "v22" + k)
            for n, w in C.items():
                for p in ("own", "eq"):
                    for u in ("three_windows_6s", "single_window_2s", "timely"):
                        z = [sum(v * Z[c, k][f"{a}|{p}|{u}"] for a, v in w.items()) for c in cl]; d = divide(P, z, [x[:, 0] * 0 for x in z]); f = P.flip(z) if u == "timely" else (np.nan,) * 4
                        R.append({"calipers": k, "set": s, "controller": n, "point": p, "rule": u, "episodes": int(sum(Z[c, k]["ep"].sum() for c in cl)), **{q + x: d[q][i] for q in ("credited", "matched", "approach", "matched share") for i, x in enumerate(("", " lo", " hi"))}, "above matched": f[0], "above matched lo": f[1], "above matched hi": f[2], "p": f[3]})
    R = pd.DataFrame(R); R.to_csv(os.path.join(OUT, "calipers.csv"), index=False); q = R[R.controller.isin(["H", "HGB-D", "H - HGB-D"]) & R.set.isin(["five", "three", "home", "tdcsfog, daphnet and home", "tdcsfog", "daphnet"]) & (R.controller == "H")]
    print(q[(q.point == "own") & (q.rule != "timely") & (q.controller != "H - HGB-D")][["set", "controller", "rule", "calipers", "episodes", "credited", "matched share", "matched share lo", "matched share hi"]].round(1).to_string(index=False)); print(q[(q.point == "eq") & (q.rule == "timely")][["set", "controller", "calipers", "credited", "above matched", "above matched lo", "above matched hi", "p"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run(AR[1]) if AR[0] == "run" else total()
