import os, sys, pickle, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import mx3_twente as m3
import mx4_reeval as m4
import mx5_anticipation as mx5
import mx_burden as mb

HD = "HGB detection model"
A_, H_, D_ = mx5.A_, mx5.H_, mx5.D_
OUTC = os.path.join(ROOT, "results_devcheck", "controllers")
LM = os.path.join(ROOT, "results_devcheck", "learner_matched")
OLD_TERMS_RAW = True
COHORTS = ("twente", "tdcsfog", "defog", "fogstar", "multimodal", "daphnet")
FKEYS = [f"x{m:g}" for m in mx5.FA_MULT]
Q = ("timely_lead1", "timely_raw", "detected", "fd", "on_windows")


def cohort_meta(c):
    return (m3.build_cohort()[0] if c == "twente" else m4.build(c)[0]).reset_index(drop=True)


def full_ev(meta):
    return m3.Ev(meta, meta["y2"].to_numpy(), np.arange(len(meta)))


def fold_scores(c, seed, s):
    h = pickle.load(open(os.path.join(mx5.OUT, c, "checkpoints", f"hgb_seed{seed}_{s}.pkl"), "rb"))
    r = pickle.load(open(os.path.join(LM, c, f"seed{seed}", f"hgbdet_{s}.pkl"), "rb"))
    b = pickle.load(open(os.path.join(mx5.OUT, c, "checkpoints", f"budget3_seed{seed}_{s}.pkl"), "rb"))
    assert np.array_equal(h["test_idx"], r["test_idx"]) and len(h["oof"]) == len(r["oof"])
    return {"te": r["test_idx"], "tr": r["tr_all"], H_: (h["oof"], h["test_score"]), HD: (r["oof"], r["test_score"]), "b": b}


def picks(sets_tr, sets_te, ev_tr, ev_te, b):
    out = {}
    def cands(t, fa):
        cs = []
        for name, S in sets_tr.items():
            for x in mb.candidates(ev_tr, S, t, fa):
                x["set"] = name
                cs.append(x)
        return cs
    def cue(p):
        return mb.cue_at(ev_te, sets_te[p["set"]][p["smooth"]], p["theta_on"], p["gap"])
    for k, t in b["targets"].items():
        cT = cands(t, k == "primary")
        p = mb.select(cT, t, None)
        out[("burden", k)] = (cue(p), p)
        if k == "primary":
            for m, f in zip(mx5.FA_MULT, FKEYS):
                p = mb.select(cT, t, m * b["fa_budget"])
                out[("frontier", f)] = (cue(p), p)
    return out


def timely_merged(ev, cue):
    d = ev.deliveries(cue, mb.GAP_W)
    ok = ev.back >= 0
    i = np.maximum(ev.back, 0)
    st = np.cumprod(d[i] & ok, axis=1).sum(1)
    return ev.has_pre & cue[i[:, 0]] & ok[:, 0] & (st >= 2) & (st <= m3.PRE_W) & ev.fresh(st)


def counts(ev, cue):
    return mb.light_counts(ev, cue)


def term_table(ev, cues, name):
    rows = []
    for (v, k), c in cues.items():
        lc = counts(ev, c)
        rows.append(pd.DataFrame({"controller": name, "variant": v, "key": k, "subject": ev.subjects, "episodes": lc["episodes"],
                                  "hours": lc["windows"] * 0.5 / 3600, "windows": lc["windows"], **{q: lc[q] for q in Q}}))
    return pd.concat(rows, ignore_index=True)


def cue_path(c, seed, name):
    d = os.path.join(OUTC, c, f"seed{seed}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name.replace("*", "star").replace(" ", "_") + ".pkl")


def save_cues(c, seed, name, cues, points=None):
    pickle.dump({"cues": {k: (np.packbits(v), len(v)) for k, v in cues.items()}, "points": points}, open(cue_path(c, seed, name), "wb"), protocol=4)


def load_cues(c, seed, name):
    z = pickle.load(open(cue_path(c, seed, name), "rb"))
    return {k: np.unpackbits(v, count=n).astype(bool) for k, (v, n) in z["cues"].items()}


def have(c, seed, subs):
    return all(os.path.exists(os.path.join(LM, c, f"seed{seed}", f"hgbdet_{s}.pkl")) and
               os.path.exists(os.path.join(mx5.OUT, c, "checkpoints", f"budget3_seed{seed}_{s}.pkl")) for s in subs)


def base(c, seed, jobs=8):
    meta = cohort_meta(c); ev = full_ev(meta); y2 = meta["y2"].to_numpy()
    subs = np.unique(meta["subject"])
    if not have(c, seed, subs):
        print(c, seed, "inputs missing; skipped", flush=True)
        return
    u = np.random.default_rng(20261210).random(len(meta))

    def one(s):
        f = fold_scores(c, seed, s)
        et, ee = m3.Ev(meta, y2, f["tr"]), m3.Ev(meta, y2, f["te"])
        p = picks({"s": mb.prepare(et, f[HD][0], u[f["tr"]])}, {"s": mb.prepare(ee, f[HD][1], u[f["te"]])}, et, ee, f["b"])
        out = {HD: {k: v[0] for k, v in p.items()}}
        for n in (A_, H_, D_):
            out[n] = {(v, k): q for (v, m, k), q in f["b"]["cues"].items() if m == n and v in ("burden", "frontier")}
        return f["te"], out, f["b"]["target"]
    R = Parallel(n_jobs=jobs)(delayed(one)(s) for s in subs)
    T = []
    for n in (A_, H_, HD, D_):
        cues = {k: np.zeros(ev.n, bool) for k in R[0][1][n]}
        for te, o, _ in R:
            for k in cues:
                cues[k][te] = o[n][k]
        save_cues(c, seed, n, cues)
        T.append(term_table(ev, cues, n))
    T = pd.concat(T, ignore_index=True)
    T["c_star"] = sum(t * len(te) for te, _, t in R) / ev.n
    old = pd.read_csv(os.path.join(LM, c, f"seed{seed}", "patient_terms.csv"))
    for n in (H_, HD, D_):
        z = eq_terms(T, n)
        for q, k in (("timely_raw" if OLD_TERMS_RAW else "timely_lead1", "timely_lead1"), ("fd", "fd")):
            assert np.allclose(z[q], old[f"{n}|{k}"]), (n, q)
    T.to_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), index=False)
    print(time.strftime("%H:%M:%S"), c, seed, "base controllers cached; equal-cue-on terms identical to devcheck_learner", flush=True)


def pivot(T, name, variant, q):
    g = T[(T.controller == name) & (T.variant == variant)]
    keys = list(dict.fromkeys(g["key"]))
    return keys, [g[g["key"] == k][q].to_numpy() for k in keys]


def eq_terms(T, name):
    _, on = pivot(T, name, "burden", "on_windows")
    _, w = pivot(T, name, "burden", "windows")
    xs = [a.sum() / b.sum() for a, b in zip(on, w)]
    return {q: mx5.interp_counts(xs, pivot(T, name, "burden", q)[1], float(T["c_star"].iloc[0])) for q in Q}


def fd_curve(T, name):
    _, fd = pivot(T, name, "frontier", "fd")
    h = pivot(T, name, "frontier", "hours")[1][0].sum()
    return [f.sum() / h for f in fd]


def support(T, names):
    xs = {n: fd_curve(T, n) for n in names}
    return xs, max(min(v) for v in xs.values()), min(max(v) for v in xs.values())


def at_support(T, name, xs, lo, hi, n=21):
    g = np.linspace(lo, hi, n) if hi > lo else np.array([lo])
    return {q: np.mean([mx5.interp_counts(xs, pivot(T, name, "frontier", q)[1], x) for x in g], axis=0) for q in Q}


def ep_hours(T):
    g = T[(T.controller == T.controller.iloc[0]) & (T.variant == T.variant.iloc[0]) & (T["key"] == T["key"].iloc[0])]
    return g["episodes"].to_numpy(float), g["hours"].to_numpy(float)


def seed_avg(tabs):
    a = tabs[0].copy()
    for t in tabs[1:]:
        assert (t["controller"] == a["controller"]).all() and (t["key"] == a["key"]).all() and np.array_equal(t["subject"], a["subject"])
    for q in Q:
        a[q] = np.mean([t[q].to_numpy() for t in tabs], axis=0)
    return a


def contrast(Ts, x, o, how, q="timely_lead1"):
    dl, df, ep, hr, rng = [], [], [], [], []
    for T in Ts:
        e, h = ep_hours(T)
        if how == "equal cue-on":
            a, b = eq_terms(T, x), eq_terms(T, o)
        else:
            xs, lo, hi = support(T, (x, o) if how == "matched FD" else how[1])
            if hi < lo:
                return None
            rng.append((round(lo, 1), round(hi, 1)))
            a, b = at_support(T, x, xs[x], lo, hi), at_support(T, o, xs[o], lo, hi)
        dl.append(a[q] - b[q]); df.append(a["fd"] - b["fd"]); ep.append(e); hr.append(h)
    dl, df, ep, hr = map(np.concatenate, (dl, df, ep, hr))
    e1 = mb.invert(dl, ep / 100, mc=mx5.N_INV)
    e2 = mb.invert(df, hr, mc=mx5.N_INV)
    return {"timely": e1[0], "lo": e1[3], "hi": e1[4], "p": e1[2], "fd": e2[0], "fd_lo": e2[3], "fd_hi": e2[4], "fd_p": e2[2], "support": rng}


def terms(c, seed):
    meta = cohort_meta(c); ev = full_ev(meta); d = os.path.join(OUTC, c, f"seed{seed}")
    cs = float(pd.read_csv(os.path.join(d, "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    names = {"base": (A_, H_, HD, D_), "hybrid": ("Hybrid (H + HGB-D)", "Hybrid mean", "Hybrid max"), "policy": ("Event-level policy",),
             "ensemble": tuple(f"{n}, seed mean" for n in (A_, H_, HD, D_))}
    for k, ns in names.items():
        ns = [n for n in ns if os.path.exists(cue_path(c, seed, n))]
        if ns:
            T = pd.concat([term_table(ev, load_cues(c, seed, n), n) for n in ns], ignore_index=True)
            T["c_star"] = cs
            T.to_csv(os.path.join(d, f"terms_{k}.csv"), index=False)


if __name__ == "__main__":
    if ARGS and ARGS[0] == "terms":
        for c in ARGS[1].split(","):
            for sd in (int(x) for x in ARGS[2].split(",")):
                terms(c, sd)
                print(time.strftime("%H:%M:%S"), c, sd, "terms recomputed from saved cues", flush=True)
    if ARGS and ARGS[0] == "base":
        for sd in (int(x) for x in ARGS[2].split(",")):
            base(ARGS[1], sd)
