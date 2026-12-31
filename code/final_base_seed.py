"""Cues of the four controllers at home with the official event list (one seed per call), same functions as devcheck_ctl.base, then the per-participant terms."""
import sys; J, SEED = int(sys.argv[1]), int(sys.argv[2]); sys.argv = sys.argv[:1]
import os, time, numpy as np, pandas as pd
import devcheck_ctl as d
from devcheck_ctl import *
_G = {}
def one(s):
    c, seed = "defog", SEED
    if not _G: meta = cohort_meta(c); _G.update(meta=meta, y2=meta["y2"].to_numpy(), u=np.random.default_rng(20261210).random(len(meta)))
    meta, y2, u = _G["meta"], _G["y2"], _G["u"]
    f = fold_scores(c, seed, s); et, ee = m3.Ev(meta, y2, f["tr"]), m3.Ev(meta, y2, f["te"])
    p = picks({"s": mb.prepare(et, f[HD][0], u[f["tr"]])}, {"s": mb.prepare(ee, f[HD][1], u[f["te"]])}, et, ee, f["b"]); out = {HD: {k: v[0] for k, v in p.items()}}
    for n in (A_, H_, D_): out[n] = {(v, k): q for (v, m, k), q in f["b"]["cues"].items() if m == n and v in ("burden", "frontier")}
    return f["te"], out, f["b"]["target"]

if __name__ == "__main__":
    c, seed = "defog", SEED; t0 = time.time(); meta = cohort_meta(c); ev = full_ev(meta); y2 = meta["y2"].to_numpy(); subs = np.unique(meta["subject"]); u = np.random.default_rng(20261210).random(len(meta))
    R = Parallel(n_jobs=J)(delayed(one)(s) for s in subs); T = []; si, esi, ns = mb._index(ev); fog = ev.fog.astype(float); fw = np.bincount(si, weights=fog, minlength=ns)
    for n in (A_, H_, HD, D_):
        cues = {k: np.zeros(ev.n, bool) for k in R[0][1][n]}
        for te, o, _ in R:
            for k in cues: cues[k][te] = o[n][k]
        save_cues(c, seed, n, cues); t = term_table(ev, cues, n); t["fog_on"] = np.concatenate([np.bincount(si, weights=fog * v, minlength=ns) for v in cues.values()]); t["fog_windows"] = np.tile(fw, len(cues)); T.append(t)
    T = pd.concat(T, ignore_index=True); T["c_star"] = sum(t * len(te) for te, _, t in R) / ev.n; T.drop(columns=["fog_on", "fog_windows"]).to_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), index=False); T.to_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_inflation.csv"), index=False)
    print("equal cue-on point", T.c_star[0], "stage 1:", open("results_devcheck/c_star.txt").read(), "|", len(cues), "points per controller", round(time.time() - t0), "s"); print(T.key.unique())
    import pickle; Q = pickle.load(open(f"results_devcheck/v20/cues/defog_seed{seed}.pkl", "rb")); b = 0; k0 = 0
    for n, s in (("A", A_), ("H", H_), ("HGB-D", HD), ("D*", D_)):
        z = load_cues(c, seed, s)
        for (v, k), x in z.items():
            if v == "burden" and (n, "main", k) in Q: a, m = Q[n, "main", k]; k0 += 1; b += int((np.unpackbits(a, count=m).astype(bool) != x).sum())
    print("cues compared with stage 1", k0, "windows that differ", b)
