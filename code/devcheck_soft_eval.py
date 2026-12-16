import os, time, pickle
from devcheck_ctl import ARGS, np, pd, m3, mx5, mb, Parallel, delayed, HD, H_, D_, OUTC, FKEYS, cohort_meta, full_ev, fold_scores, save_cues, load_cues, term_table
import devcheck_guard as G
from devcheck_hybrid2 import View, cands
from devcheck_onset import SHIFTS, shifted_labels
from devcheck_soft import OUT, MODELS


CS, SD = ("twente", "tdcsfog"), 42
HS, DS, HW = MODELS


def cues(c, jobs):
    meta = cohort_meta(c); ev = full_ev(meta); y2 = meta["y2"].to_numpy(); subs = np.unique(meta["subject"]); u = np.random.default_rng(20261210).random(len(meta))

    def one(s):
        f = fold_scores(c, SD, s); b, tr, te = f["b"], f["tr"], f["te"]; et, ee = m3.Ev(meta, y2, tr), m3.Ev(meta, y2, te); vt, ve = View(et), View(ee); out = {}
        for n in (*MODELS, H_):
            if n == H_:
                x = f[H_]
            else:
                z = pickle.load(open(os.path.join(OUT, c, f"seed{SD}", f"{n}_{s}.pkl"), "rb")); assert np.array_equal(z["tr_all"], tr) and np.array_equal(z["test_idx"], te); x = (z["oof"], z["test_score"])
            St, Se = mb.prepare(et, x[0], u[tr]), mb.prepare(ee, x[1], u[te]); C = cands(vt, St, [(k, t, k == "primary") for k, t in b["targets"].items()], n)
            q = {("burden", k): mb.select(C[k], t, None) for k, t in b["targets"].items()}; q.update({("frontier", k): mb.select(C["primary"], b["targets"]["primary"], m * b["fa_budget"]) for m, k in zip(mx5.FA_MULT, FKEYS)})
            out[n] = {k: ve.cue(Se[p["smooth"]], p["theta_on"], max(p["theta_on"] - p["gap"], 0.0)) for k, p in q.items()}
        return te, out
    R = Parallel(n_jobs=jobs)(delayed(one)(s) for s in subs)
    for n in (*MODELS, H_):
        Z = {k: np.zeros(ev.n, bool) for k in R[0][1][n]}
        for te, o in R:
            for k in Z:
                Z[k][te] = o[n][k]
        if n == H_:
            old = load_cues(c, SD, H_); assert all(np.array_equal(old[k], Z[k]) for k in Z)
        else:
            save_cues(c, SD, n, Z)
    print(time.strftime("%H:%M:%S"), c, "cues saved; H rebuilt exactly", flush=True)


NM = (HS, HW, DS, H_, HD, D_)


def terms(c):
    meta = cohort_meta(c); cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{SD}", "terms_base.csv"), nrows=1)["c_star"].iloc[0]); Q = {n: load_cues(c, SD, n) for n in NM}; out = {}
    for d in SHIFTS:
        ev = m3.Ev(meta, shifted_labels(meta, d), np.arange(len(meta))); fog = G.fog_mask(ev); i = np.searchsorted(ev.subjects, ev.subj); T = []
        for n in NM:
            t = term_table(ev, Q[n], n); t["fog_on"] = np.concatenate([np.bincount(i[fog & q], minlength=len(ev.subjects)) for q in Q[n].values()]).astype(float); t["fog_windows"] = np.tile(np.bincount(i[fog], minlength=len(ev.subjects)), len(Q[n])).astype(float); T.append(t)
        T = pd.concat(T, ignore_index=True); T["c_star"] = cs; out[d] = T
    return out


def diff(T, x, o, how):
    a, b = G.levels(T, x, how, (x, o)), G.levels(T, o, how, (x, o)); e, h = G.ep_hours(T)
    return {"t": a["timely_lead1"] - b["timely_lead1"], "g": a["fog_on"] - b["fog_on"], "f": a["fd"] - b["fd"], "c": a["on_windows"] - b["on_windows"], "ep": e, "fw": G.fogw(T), "hr": h}


def stat(Z):
    z = {k: np.concatenate([np.mean([d[k] for d in ds], axis=0) for ds in Z]) for k in Z[0][0]}; r = {}
    for k, n, den in (("timely", "t", z["ep"] / 100), ("fogtime", "g", z["fw"] / 100), ("cue_on", "c", z["hr"] * 72), ("fd", "f", z["hr"])):
        q = mb.invert(z[n], den, mc=mx5.N_INV); r.update({k: q[0], f"{k}_lo": q[3], f"{k}_hi": q[4], f"{k}_p": q[2]})
    return r


def main():
    T = {c: terms(c) for c in CS}; rows = []
    for how in ("matched FD", "equal cue-on"):
        for x, o in ((HS, H_), (HW, H_), (HS, HW), (DS, HD), (HS, DS), (H_, HD), (HS, HD), (HW, HD), (DS, D_), (HS, D_), (HW, D_), (H_, D_)):
            for sc, cs in (("pooled", CS), ("twente", CS[:1]), ("tdcsfog", CS[1:])):
                Z = {c: {d: diff(T[c][d], x, o, how) for d in SHIFTS} for c in cs}
                for lab, ds in [("mean", SHIFTS)] + [(f"{d / 2:+.1f}", (d,)) for d in SHIFTS]:
                    rows.append({"how": how, "scope": sc, "x": x, "o": o, "shift": lab, **stat([[Z[c][d] for d in ds] for c in cs])})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "soft_contrasts_seed42.csv"), index=False); R["c"] = R.x.str[:10] + " - " + R.o.str[:10]; R["v"] = [G.fmt(r, "timely") for _, r in R.iterrows()]
    cols = ["mean", "-1.0", "-0.5", "+0.0", "+0.5", "+1.0"]; print(R.pivot(index=["how", "c", "scope"], columns="shift", values="v")[cols].to_string())
    m = R[(R["shift"] == "mean") & (R.scope == "pooled")]; print(pd.DataFrame({"how": m.how, "c": m.c, **{k: [G.fmt(r, k) for _, r in m.iterrows()] for k in ("timely", "fogtime", "cue_on", "fd")}}).to_string(index=False))
    q = lambda x, o, s, sc="pooled": R[(R.how == "matched FD") & (R.x == x) & (R.o == o) & (R["shift"] == s) & (R.scope == sc)].iloc[0]; rg = lambda x: np.ptp([q(x, D_, s).timely for s in cols[1:]])
    for n, x in (("H-soft", HS), ("H-wide (descriptive)", HW)):
        v = {"1 five-shift mean vs H, lower bound > 0": q(x, H_, "mean").timely_lo > 0, "2 shift 0 vs H >= 0": q(x, H_, "+0.0").timely >= 0, "3 mean > 0 in each cohort": all(q(x, H_, "mean", c).timely > 0 for c in CS), f"4 range vs D* smaller ({rg(x):.2f} vs {rg(H_):.2f})": rg(x) < rg(H_), "5 guard: FoG time vs H not below 0": not q(x, H_, "mean").fogtime_hi < 0}
        print(n, {k: bool(b) for k, b in v.items()}, "->", "GO" if all(v.values()) else "NO-GO")
    w = q(HS, HW, "mean"); print("6 H-soft - H-wide:", G.fmt(w, "timely"), "credited to the wider target" if w.timely_lo <= 0 <= w.timely_hi else "separable")


if __name__ == "__main__":
    if ARGS and ARGS[0] == "cues":
        for c in CS:
            cues(c, int(os.environ.get("JOBS", "3")))
    else:
        main()
