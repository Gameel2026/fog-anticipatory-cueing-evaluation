import os, sys, pickle, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np
import devcheck_replication as dr
import mx_burden as mb, mx3_twente as m3, mx4_reeval as m4, mx5_anticipation as mx5
from devcheck_ctl import cohort_meta, full_ev, load_cues, A_, H_, HD, D_, Parallel, delayed
from devcheck_inflation import fold_scores
OUT = os.path.join("results_devcheck", "v20", "cues"); os.makedirs(OUT, exist_ok=True)
SHORT = {H_: "H", HD: "HGB-D", A_: "A", D_: "D*"}; LOW = {"0.005": 0.005, "0.01": 0.01, "0.02": 0.02, "0.03": 0.03}
FIX = {"smooth 2 s": (4, None), "smooth 4 s": (8, None), "smooth 2 s, no hysteresis": (4, 0.0), "smooth 4 s, no hysteresis": (8, 0.0), "raw": (1, 0.0)}

def share(ev, s, on, off):
    up = s >= on; i = np.flatnonzero(up | (s < off) | ev.first); return float(np.diff(np.r_[i, len(s)])[up[i]].sum() / len(s))


def reach(s, first, g):
    if g == 0:
        return s
    out = []; h = 0.0
    for x, f in zip(s.tolist(), first.tolist()):
        h = x if f else max(x, min(h, x + g)); out.append(h)
    return np.array(out)


def table(ev, S, targets):
    out = {k: [] for k in targets}; tg = np.array(list(targets.values())); n = ev.n
    for k, s in S.items():
        vals = np.r_[np.unique(s), np.inf]; top = len(vals) - 1
        for g in mb.HGAPS:
            c = n - np.searchsorted(np.sort(reach(s, ev.first, g)), vals, side="left"); T = {}; C = {}
            def on(i):
                if i not in C:
                    C[i] = share(ev, s, vals[i], max(vals[i] - g, 0.0))
                return C[i]
            for key, t in targets.items():
                hi = int(np.clip(np.searchsorted(-c / n, -t, side="left"), 1, top)); lo = hi - 1
                while lo > 0 and on(lo) <= t:
                    lo -= 1; hi -= 1
                while hi < top and on(hi) > t:
                    lo += 1; hi += 1
                q = lo if abs(on(lo) - t) <= abs(on(hi) - t) else hi
                if q not in T:
                    x = mb.cue_at(ev, s, vals[q], g); T[q] = [float(m3.fast_metrics(ev, x, u)["timely_lead1_%"]) for u in (False, True)]
                out[key].append({"smooth": k, "theta_on": float(vals[q]), "gap": g, "dist": abs(on(q) - t), "oof_timely_lead1_%": T[q][0], "merged": T[q][1]})
    return out


def fold(c, sd, s, meta, u):
    y2 = meta["y2"].to_numpy(); f = fold_scores(c, sd, s); d = pickle.load(open(os.path.join(m4.OUT, c, "checkpoints", f"fold_F4_pre8_seed{sd}_{s}.pkl"), "rb")); assert np.array_equal(d["tr_all"], f["tr"]) and np.array_equal(d["test_idx"], f["te"]); f[D_] = (d["oof"], d["test_score"])
    et, ee = m3.Ev(meta, y2, f["tr"]), m3.Ev(meta, y2, f["te"]); tg = {**f["b"]["targets"], **LOW}; out = {}
    for n in SHORT:
        A, B = mb.prepare(et, f[n][0], u[f["tr"]]), mb.prepare(ee, f[n][1], u[f["te"]]); T = table(et, A, tg)
        for k, t in tg.items():
            P = {"main": mb.select(T[k], t), "merged selection": mb.select([{**x, "oof_timely_lead1_%": x["merged"]} for x in T[k]], t)}
            for v, (w, g) in FIX.items():
                P[v] = mb.select([x for x in T[k] if x["smooth"] == w and (g is None or x["gap"] == g)], t)
            for v, p in P.items():
                out[n, v, k] = mb.cue_at(ee, B[p["smooth"]], p["theta_on"], p["gap"])
    return f["te"], out


def run(c, sd, jobs):
    f = os.path.join(OUT, f"{c}_seed{sd}.pkl")
    if os.path.exists(f):
        return
    t0 = time.time(); meta = cohort_meta(c); ev = full_ev(meta); u = np.random.default_rng(20261210).random(len(meta)); R = Parallel(n_jobs=jobs)(delayed(fold)(c, sd, s, meta, u) for s in np.unique(meta["subject"])); Q = {k: np.zeros(ev.n, bool) for k in R[0][1]}
    for te, o in R:
        for k, x in o.items():
            Q[k][te] = x
    bad = 0; tot = 0
    for n in SHORT:
        for (v, k), x in load_cues(c, sd, n).items():
            if v == "burden":
                tot += 1; bad += int((Q[n, "main", k] != np.asarray(x, bool)).sum())
    pickle.dump({(SHORT[n], v, k): (np.packbits(x), len(x)) for (n, v, k), x in Q.items()}, open(f + ".tmp", "wb"), protocol=4); os.replace(f + ".tmp", f); print(time.strftime("%H:%M:%S"), c, sd, f"{time.time() - t0:.0f} s; saved cues compared {tot}, windows that differ {bad}", flush=True)


if __name__ == "__main__":
    for c in AR[0].split(","):
        for sd in (int(x) for x in AR[1].split(",")):
            run(c, sd, int(AR[2]))
