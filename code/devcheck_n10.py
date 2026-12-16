import os
import numpy as np, pandas as pd
import pickle
from devcheck_anchor import score_files
from devcheck_ctl import ARGS, mx5, mb, m3, A_, H_, HD, D_, OUTC, COHORTS, cohort_meta, full_ev, load_cues, picks, Parallel, delayed
from devcheck_inflation import fold_scores

SEED = 42
VARS = {"re-selected (all smoothing)": mb.SMOOTH, "smoothing forced to 2 s": (4,), "smoothing forced to 4 s": (8,)}
SHORT = {A_: "A", H_: "H", HD: "HGB-D", D_: "D*"}


def run(c, jobs):
    meta = cohort_meta(c); ev = full_ev(meta); y2 = meta["y2"].to_numpy(); subs = np.unique(meta["subject"])
    u = np.random.default_rng(20261210).random(len(meta))

    def one(s):
        f = fold_scores(c, SEED, s)
        et, ee = m3.Ev(meta, y2, f["tr"]), m3.Ev(meta, y2, f["te"])
        d = pickle.load(open(score_files(c, s)[D_], "rb"))
        assert np.array_equal(d["tr_all"], f["tr"]) and np.array_equal(d["test_idx"], f["te"])
        f[D_] = (d["oof"], d["test_score"])
        out = {}
        for n in SHORT:
            Str, Ste = mb.prepare(et, f[n][0], u[f["tr"]]), mb.prepare(ee, f[n][1], u[f["te"]])
            for v, ks in VARS.items():
                p = picks({"s": {k: Str[k] for k in ks}}, {"s": {k: Ste[k] for k in ks}}, et, ee, f["b"])
                out[f"{SHORT[n]}, {v}"] = {k: q[0] for k, q in p.items() if k[0] == "burden"}
        return f["te"], out
    R = Parallel(n_jobs=jobs)(delayed(one)(s) for s in subs)
    names = list(R[0][1])
    cues = {v: {k: np.zeros(ev.n, bool) for k in R[0][1][v]} for v in names}
    for te, o in R:
        for v in names:
            for k in cues[v]:
                cues[v][k][te] = o[v][k]
    for n in SHORT:
        cues[SHORT[n] + " (saved)"] = {k: x for k, x in load_cues(c, SEED, n).items() if k[0] == "burden"}
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{SEED}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    hrs = ev.n * 0.5 / 3600; E = len(ev.es); rows = []
    for v, cu in cues.items():
        xs = [float(x.mean()) for x in cu.values()]
        q = mx5.interp_counts(xs, [np.array([mb.false_deliveries(ev, x).sum(), mb.light_counts(ev, x)["timely_lead1"].sum(),
                                             sum(((L <= 4) & fl).sum() for L, fl in [run_lengths(ev, x)])]) for x in cu.values()], cs)
        rows.append({"cohort": c, "cue": v, "FD/h": q[0] / hrs, "timely %": 100 * q[1] / E, "FD <= 2 s share %": 100 * q[2] / max(q[0], 1e-9)})
    return rows


def run_lengths(ev, cue):
    d = ev.deliveries(cue, mb.GAP_W); rs = d & ~(np.r_[False, d[:-1]] & ~ev.first)
    rid = np.cumsum(rs) * d; nr = int(rs.sum())
    L = np.bincount(rid[d], minlength=nr + 1)[1:]
    z = np.bincount(rid[d], weights=ev.zone[d].astype(float), minlength=nr + 1)[1:] == 0
    return L, z


if __name__ == "__main__":
    cs = ARGS[0].split(",") if ARGS else COHORTS
    R = pd.DataFrame([r for c in cs for r in run(c, int(os.environ.get("JOBS", "6")))])
    R.to_csv(os.path.join(OUTC, "n10_forced_smoothing_seed42.csv"), index=False)
    pd.set_option("display.width", 200); print(R.round(2).to_string(index=False))
