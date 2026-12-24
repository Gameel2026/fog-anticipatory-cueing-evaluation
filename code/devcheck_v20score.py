import os, sys, pickle, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import devcheck_refit as rf
import mx_burden as mb
from devcheck_newref import credit, triggers
from devcheck_episodes import weights
from devcheck_ctl import OUTC, Parallel, delayed
V20 = os.path.join("results_devcheck", "v20"); CUES = os.path.join(V20, "cues"); PT = os.path.join(V20, "parts"); os.makedirs(PT, exist_ok=True)
CTL = ("H", "HGB-D", "A", "D*"); LV = (0.05, 0.10, 0.20, 0.30, 0.40); PUB = ("three_windows_6s", "single_window_2s"); LOW = ("0.005", "0.01", "0.02", "0.03")


def points(Q, cs):
    P = {}
    on = {k: float(x.mean()) for k, x in Q.items()}; own = {n: on[n, "main", "primary"] for n in CTL}
    for n in CTL:
        for v in dict.fromkeys(k[1] for k in Q):
            ks = [k for k in Q if k[0] == n and k[1] == v]; full = [k for k in ks if k[2] not in LOW]; xs = [on[k] for k in ks]; g = [on[k] for k in full]
            def at(K, X, x):
                i, j, w = weights(X, x); return [(K[i], 1 - w), (K[j], w)], (1 - w) * X[i] + w * X[j]
            P[n, v, "eq"] = at(full, g, cs)
            if v in ("main", "raw"):
                for l in LV:
                    P[n, v, f"{l:.2f}"] = at(ks, xs, l)
                P[n, v, "own"] = ([((n, v, "primary"), 1.0)], own[n]) if v == "main" else at(ks, xs, own[n])
            if v in ("smooth 2 s", "smooth 4 s", "merged selection"):
                P[n, v, "own"] = ([((n, v, "primary"), 1.0)], on[n, v, "primary"])
    return P


def run(c, seeds):
    todo = [s for s in seeds if not os.path.exists(os.path.join(PT, f"{c}_seed{s}.npz"))]
    if not todo:
        return
    t0 = time.time(); R, ev = rf.make(c); si, esi, ns = mb._index(ev); fog = ev.fog.astype(bool); bc = lambda a: np.bincount(si, weights=a.astype(float), minlength=ns)
    for sd in todo:
        Q = {k: np.unpackbits(b, count=n).astype(bool) for k, (b, n) in pickle.load(open(os.path.join(CUES, f"{c}_seed{sd}.pkl"), "rb")).items()}; P = points(Q, rf.cstar(c, sd)); M, B = {}, {}; out = {}
        for (n, v, p), (mix, x) in P.items():
            o = {}
            for u in PUB + ("timely", "single runs"):
                if (u in PUB and v not in ("main", "raw")) or (u == "single runs" and p != "own"):
                    continue
                z = 0
                for k, w in mix:
                    if w == 0:
                        continue
                    if (k, u) not in M:
                        q = Q[k]; t = triggers(ev, q) if u == PUB[0] else None; M[k, u] = R.parts(credit(ev, R.p.ctrl, q, u, t).astype(float), credit(ev, R.p.at, q, u, t).astype(float))
                    z = z + w * M[k, u]
                out[f"{n}|{v}|{p}|{u}"] = z.astype(np.float32)
            b = 0
            for k, w in mix:
                if k not in B:
                    q = Q[k]; B[k] = np.column_stack([mb.false_deliveries(ev, q), bc(q & fog), bc(q), mb.light_counts(ev, q)["detected"]])
                b = b + w * B[k]
            out[f"{n}|{v}|{p}|burden"] = b; out[f"{n}|{v}|{p}|x"] = np.array(x)
        out["hours"], out["fog"], out["windows"] = np.bincount(si, minlength=ns) * 0.5 / 3600, bc(fog), np.bincount(si, minlength=ns).astype(float); np.savez(os.path.join(PT, f"{c}_seed{sd}.npz"), **out); print(time.strftime("%H:%M:%S"), c, sd, f"{time.time() - t0:.0f} s", len(M), "credited", flush=True)


if __name__ == "__main__":
    S = [int(x) for x in AR[1].split(",")]; Parallel(n_jobs=int(AR[2]))(delayed(run)(c, S) for c in AR[0].split(","))
