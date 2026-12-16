import os, time, pickle
from devcheck_ctl import ARGS, np, pd, m3, mx5, mb, Parallel, delayed, HD, H_, D_, A_, OUTC, FKEYS, cohort_meta, full_ev, fold_scores, save_cues, term_table, contrast, eq_terms, support, at_support, ep_hours
from devcheck_policy import PO, BKEYS, Sim, value, fit_theta, nscore, decode

CAPS = {f"{H_}, capped": H_, f"{HD}, capped": HD, f"{D_}, capped": D_}
GRID = [np.r_[np.eye(8)[0], np.eye(8)[0], (np.log2(M) - 3) / 2, np.log2(L / 4), g] for M in (4, 6, 8, 12, 16, 4096) for L in (4, 8, 16) for g in (0.1, 0.3, 0.6, 1.0)]


def stream(ev, z):
    X = np.zeros((ev.n, 8)); X[:, 0] = mb.smooth(ev, z, 4)
    return X


def capped(c, seed, jobs):
    meta = cohort_meta(c); y2 = meta["y2"].to_numpy(); ev = full_ev(meta); subs = np.unique(meta["subject"]); parts = mx5.cohort_parts(c)

    def one(s):
        f = fold_scores(c, seed, s); d = pickle.load(open(parts["fold_pkl"](seed, s), "rb"))
        tr, te, b = f["tr"], f["te"], f["b"]
        assert np.array_equal(d["tr_all"], tr) and np.array_equal(d["test_idx"], te)
        f[D_] = (d["oof"], d["test_score"]); et, ee = m3.Ev(meta, y2, tr), m3.Ev(meta, y2, te); out, info = {}, []
        for name, src in CAPS.items():
            a, t = f[src]; st, se = Sim(et, stream(et, nscore(a, a))), Sim(ee, stream(ee, nscore(a, t))); out[name] = {}
            for v, k, tg, fa in [("burden", k, b["targets"][k], None) for k in BKEYS] + [("frontier", k, b["target"], m * b["fa_budget"]) for m, k in zip(mx5.FA_MULT, FKEYS)]:
                vals = []
                for p in GRID:
                    st.last = None; vals.append(value(st, p, tg, fa))
                p = GRID[int(np.argmax(vals))]; st.last = None; th, _ = fit_theta(st, p, tg); _, _, M, L, g = decode(p)
                w = p[:8]; se.run(np.ascontiguousarray(se.X @ w), np.ascontiguousarray(se.X @ w), th, th - g, M, L)
                out[name][(v, k)] = se.st >= 0; info.append({"controller": name, "subject": s, "variant": v, "key": k, "M": M, "L": L, "g": g})
        return te, out, info
    R = Parallel(n_jobs=jobs)(delayed(one)(s) for s in subs); T = []
    for n in CAPS:
        cues = {k: np.zeros(ev.n, bool) for k in R[0][1][n]}
        for te, o, _ in R:
            for k in cues:
                cues[k][te] = o[n][k]
        save_cues(c, seed, n, cues); T.append(term_table(ev, cues, n))
    T = pd.concat(T, ignore_index=True); T["c_star"] = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    T.to_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_capped.csv"), index=False)
    pd.DataFrame([i for r in R for i in r[2]]).to_csv(os.path.join(OUTC, c, f"seed{seed}", "capped_choices.csv"), index=False)
    print(time.strftime("%H:%M:%S"), c, "capped controls done", flush=True)


def periodic(ev, M, T, rng):
    seg = np.cumsum(ev.first) - 1; st = np.flatnonzero(ev.first); pos = np.arange(ev.n) - st[seg]
    return (pos + rng.integers(0, T, len(st))[seg]) % T < M


def report(c, seed):
    ev = full_ev(cohort_meta(c)); d = os.path.join(OUTC, c, f"seed{seed}")
    T = pd.concat([pd.read_csv(os.path.join(d, f"terms_{k}.csv")) for k in ("base", "policy", "capped")], ignore_index=True)
    pol = pd.DataFrame([i for f in os.listdir(os.path.join(d, "policy")) for i in pickle.load(open(os.path.join(d, "policy", f), "rb"))[3]])
    z = [decode(p) for p in pol.params]; pol["M_s"], pol["L_s"] = [a[2] / 2 for a in z], [a[3] / 2 for a in z]
    print(c, "learned max duration and off period, s, quartiles by key"); print(pol.groupby(["variant", "key"])[["M_s", "L_s", "train_cue_on", "train_fd"]].quantile([.25, .5, .75]).unstack().round(2).to_string())
    names = [D_, HD, H_, A_, PO, *CAPS]; e, h = ep_hours(T); xs, lo, hi = support(T, names); rows = []
    print("common FD support, all controllers", round(lo, 1), round(hi, 1))
    for how in ("equal cue-on", "matched FD"):
        for n in names:
            a = eq_terms(T, n) if how == "equal cue-on" else at_support(T, n, xs[n], lo, hi)
            rows.append({"cohort": c, "how": how, "controller": n, "timely": 100 * a["timely_lead1"].sum() / e.sum(), "coverage": 100 * a["detected"].sum() / e.sum(), "fd": a["fd"].sum() / h.sum(), "cue_on": 100 * a["on_windows"].sum() / (h.sum() * 7200)})
    for M in (4, 6, 8):
        for T0 in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
            if T0 - M < 4:
                continue
            q = [mb.light_counts(ev, periodic(ev, M, T0, np.random.default_rng(i))) for i in range(10)]
            rows.append({"cohort": c, "how": "periodic, no sensor", "controller": f"{M / 2:g} s every {T0 / 2:g} s", "timely": np.mean([100 * x["timely_lead1"].sum() / e.sum() for x in q]), "coverage": np.mean([100 * x["detected"].sum() / e.sum() for x in q]), "fd": np.mean([x["fd"].sum() / h.sum() for x in q]), "cue_on": np.mean([100 * x["on_windows"].sum() / ev.n for x in q])})
    r = pd.DataFrame(rows); r.to_csv(os.path.join(d, "policy_check.csv"), index=False); print(r.round(1).to_string(index=False), flush=True)
    return T


if __name__ == "__main__":
    cs, seed = ARGS[0].split(","), 42; Ts = {}
    for c in cs:
        if not os.path.exists(os.path.join(OUTC, c, f"seed{seed}", "terms_capped.csv")):
            capped(c, seed, int(os.environ.get("JOBS", "4")))
        Ts[c] = report(c, seed)
    rows = []
    for how in ("matched FD", "equal cue-on"):
        for sc, g in [("pooled", cs)] + [(c, [c]) for c in cs]:
            for x, o in [(PO, f"{H_}, capped"), (PO, f"{HD}, capped"), (PO, f"{D_}, capped"), (f"{H_}, capped", H_), (f"{HD}, capped", HD), (f"{D_}, capped", D_), (f"{H_}, capped", f"{HD}, capped"), (f"{H_}, capped", f"{D_}, capped")]:
                for q in ("timely_lead1", "detected"):
                    r = contrast([Ts[c] for c in g], x, o, how, q)
                    rows.append({"how": how, "scope": sc, "x": x, "o": o, "metric": q, **({} if r is None else {k: r[k] for k in ("timely", "lo", "hi", "p", "fd")})})
    r = pd.DataFrame(rows); r.to_csv(os.path.join(OUTC, "policy_check_contrasts_seed42.csv"), index=False); print(r.round(3).to_string(index=False))
