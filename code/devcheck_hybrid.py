import os, time
from devcheck_ctl import ARGS, np, pd, m3, mb, Parallel, delayed, HD, H_, OUTC, cohort_meta, full_ev, fold_scores, picks, have, save_cues, term_table

HY = "Hybrid (H + HGB-D)"
MODES = {HY: ("mean", "max"), "Hybrid mean": ("mean",), "Hybrid max": ("max",)}


def rank_map(ref, x):
    r = np.sort(np.asarray(ref, float))
    return np.searchsorted(r, np.asarray(x, float), side="right") / len(r)


def fuse(f):
    a_tr, a_te = rank_map(f[H_][0], f[H_][0]), rank_map(f[H_][0], f[H_][1])
    b_tr, b_te = rank_map(f[HD][0], f[HD][0]), rank_map(f[HD][0], f[HD][1])
    return {"mean": ((a_tr + b_tr) / 2, (a_te + b_te) / 2), "max": (np.maximum(a_tr, b_tr), np.maximum(a_te, b_te))}


def run(c, seed, jobs=8):
    meta = cohort_meta(c); ev = full_ev(meta); y2 = meta["y2"].to_numpy(); subs = np.unique(meta["subject"])
    if not have(c, seed, subs):
        print(c, seed, "inputs missing; skipped", flush=True)
        return
    u = np.random.default_rng(20261210).random(len(meta))

    def one(s):
        f = fold_scores(c, seed, s)
        et, ee = m3.Ev(meta, y2, f["tr"]), m3.Ev(meta, y2, f["te"])
        fu = fuse(f)
        St = {k: mb.prepare(et, v[0], u[f["tr"]]) for k, v in fu.items()}
        Se = {k: mb.prepare(ee, v[1], u[f["te"]]) for k, v in fu.items()}
        out = {}
        for n, ks in MODES.items():
            out[n] = picks({k: St[k] for k in ks}, {k: Se[k] for k in ks}, et, ee, f["b"])
        return s, f["te"], out, f["b"]["target"]
    R = Parallel(n_jobs=jobs)(delayed(one)(s) for s in subs)
    T, ch = [], []
    for n in MODES:
        cues = {k: np.zeros(ev.n, bool) for k in R[0][2][n]}
        for s, te, o, _ in R:
            for k, (cue, p) in o[n].items():
                cues[k][te] = cue
                ch.append({"controller": n, "subject": s, "variant": k[0], "key": k[1], "fusion": p["set"], "smooth": p["smooth"], "gap": p["gap"]})
        save_cues(c, seed, n, cues)
        T.append(term_table(ev, cues, n))
    T = pd.concat(T, ignore_index=True)
    T["c_star"] = sum(t * len(te) for _, te, _, t in R) / ev.n
    d = os.path.join(OUTC, c, f"seed{seed}")
    T.to_csv(os.path.join(d, "terms_hybrid.csv"), index=False)
    pd.DataFrame(ch).to_csv(os.path.join(d, "hybrid_choices.csv"), index=False)
    print(time.strftime("%H:%M:%S"), c, seed, "hybrid done", flush=True)


if __name__ == "__main__":
    for sd in (int(x) for x in ARGS[1].split(",")):
        run(ARGS[0], sd, int(os.environ.get("JOBS", "8")))
