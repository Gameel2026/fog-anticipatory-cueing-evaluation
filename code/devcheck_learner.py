import os, sys, time, pickle
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import mx3_twente as m3
import mx4_reeval as m4
import mx5_anticipation as mx5
import mx_burden as mb

HD = "HGB detection model"
OUTL = os.path.join(ROOT, "results_devcheck", "learner_matched")
COHORTS = ("twente", "tdcsfog", "defog", "fogstar", "multimodal", "daphnet")
PAIRS = ((mx5.H_, HD), (HD, mx5.D_), (mx5.H_, mx5.D_))


def log(cohort, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{cohort}] " + msg
    print(line, flush=True)
    os.makedirs(OUTL, exist_ok=True)
    with open(os.path.join(OUTL, f"run_log_{os.environ.get('COMPUTERNAME', 'host')}.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cohort(cohort, seeds):
    parts = mx5.cohort_parts(cohort)
    meta, X_h, fit_h = parts["meta"], parts["X_h"], parts["fit_h"]
    y2 = meta["y2"].to_numpy(); groups = meta["subject"].to_numpy()
    yu = (m3.relabel(meta, y2, 8, m4.POST_W) != 0).astype(int)
    eligible = meta["pos"].to_numpy() >= m4.CTX - 1
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    u = np.random.default_rng(20261210).random(len(meta))
    subs = np.unique(groups)
    ck5 = os.path.join(mx5.OUT, cohort, "checkpoints")
    for seed in seeds:
        d_out = os.path.join(OUTL, cohort, f"seed{seed}")
        os.makedirs(d_out, exist_ok=True)
        if not all(os.path.exists(os.path.join(ck5, f"budget3_seed{seed}_{s}.pkl")) for s in subs):
            log(cohort, f"seed {seed}: burden checkpoints missing; skipped")
            continue
        t0 = time.time()
        folds = []
        for s in subs:
            f = os.path.join(d_out, f"hgbdet_{s}.pkl")
            d = pickle.load(open(parts["fold_pkl"](seed, s), "rb"))
            if os.path.exists(f):
                r = pickle.load(open(f, "rb"))
            else:
                t1 = time.time()
                te = np.flatnonzero(groups == s); train_pat = np.unique(groups[groups != s])
                oof, tr_all, test, _ = mx5.nested_scores(fit_h, X_h, yu, eligible, groups, train_pat, te, seed)
                assert np.array_equal(tr_all, d["tr_all"]) and np.array_equal(te, d["test_idx"])
                th = m3.select_rule(m3.Ev(meta, y2, tr_all), oof, yu[tr_all], m3.GRID)
                r = {"subject": s, "test_idx": te, "tr_all": tr_all, "oof": oof, "test_score": test,
                     "th": tuple(float(v) for v in th), "seconds": time.time() - t1}
                tmp = f + ".tmp"
                pickle.dump(r, open(tmp, "wb"), protocol=4); os.replace(tmp, f)
                log(cohort, f"seed {seed} patient {s}: HGB-D {r['seconds']:.0f} s")
            te, tr_all = r["test_idx"], r["tr_all"]
            ev_tr, ev_te = m3.Ev(meta, y2, tr_all), m3.Ev(meta, y2, te)
            b = pickle.load(open(os.path.join(ck5, f"budget3_seed{seed}_{s}.pkl"), "rb"))
            S_tr, S_te = mb.prepare(ev_tr, r["oof"], u[tr_all]), mb.prepare(ev_te, r["test_score"], u[te])
            cues = {}
            for k, t in b["targets"].items():
                pt = mb.select(mb.candidates(ev_tr, S_tr, t, k == "primary"), t, None)
                cues[("burden", HD, k)] = mb.cue_at(ev_te, S_te[pt["smooth"]], pt["theta_on"], pt["gap"])
                for n in (mx5.H_, mx5.D_):
                    cues[("burden", n, k)] = b["cues"][("burden", n, k)]
            folds.append({"target": b["target"], "test_idx": te, "cues": cues})
        allc = {}
        for fo in folds:
            for k, c in fo["cues"].items():
                allc.setdefault(k, np.zeros(ev.n, bool))[fo["test_idx"]] = c
        names = [mx5.H_, HD, mx5.D_]
        c_star, terms, single = mx5.equal_cueon(ev, allc, folds, names, ev.n)
        ref = os.path.join(mx5.OUT, cohort, f"equal_cueon_patient_terms_seed{seed}.csv")
        if os.path.exists(ref):
            old = pd.read_csv(ref)
            for q in ("timely_lead1", "fd"):
                assert np.allclose(old[f"{mx5.H_}|{q}"].to_numpy(), terms[f"{mx5.H_}|{q}"].to_numpy())
        terms.insert(0, "cohort", cohort)
        terms.to_csv(os.path.join(d_out, "patient_terms.csv"), index=False)
        single.insert(0, "cohort", cohort); single.insert(1, "seed", seed)
        single.to_csv(os.path.join(d_out, "controllers.csv"), index=False)
        log(cohort, f"seed {seed}: done in {(time.time() - t0) / 60:.1f} min; c* {100 * c_star:.2f}%")


def contrast(T, x, o):
    return mx5.contrast_row(f"{x} - {o}", x, o, T[f"{x}|timely_lead1"] - T[f"{o}|timely_lead1"], T["episodes"],
                            T[f"{x}|fd"] - T[f"{o}|fd"], T["hours"])


def summary():
    rows = []
    for seed in mx5.SEEDS:
        tabs = {c: pd.read_csv(f) for c in COHORTS
                for f in [os.path.join(OUTL, c, f"seed{seed}", "patient_terms.csv")] if os.path.exists(f)}
        scopes = [("pooled primary cohorts", mx5.POOL_OK), ("pooled independent cohorts", mx5.INDEP)]
        scopes += [(mx5.LABEL[c], (c,)) for c in COHORTS]
        for label, cs in scopes:
            if not all(c in tabs for c in cs):
                continue
            T = pd.concat([tabs[c] for c in cs], ignore_index=True)
            for x, o in PAIRS:
                rows.append({"seed": seed, "scope": label, "episodes": int(T["episodes"].sum()), **contrast(T, x, o)})
    agg = {}
    for c in COHORTS:
        ps = [os.path.join(OUTL, c, f"seed{s}", "patient_terms.csv") for s in mx5.SEEDS]
        if not all(os.path.exists(p) for p in ps):
            continue
        tabs = [pd.read_csv(p) for p in ps]
        for t in tabs[1:]:
            assert np.array_equal(t["subject"].to_numpy(), tabs[0]["subject"].to_numpy())
        a = tabs[0][["cohort", "subject", "episodes", "hours"]].copy()
        for n in (mx5.H_, HD, mx5.D_):
            for q in ("timely_lead1", "fd"):
                a[f"{n}|{q}"] = np.mean([t[f"{n}|{q}"].to_numpy() for t in tabs], axis=0)
        agg[c] = a
    scopes = [("pooled primary cohorts", mx5.POOL_OK), ("pooled independent cohorts", mx5.INDEP)]
    scopes += [(mx5.LABEL[c], (c,)) for c in COHORTS]
    for label, cs in scopes:
        if not all(c in agg for c in cs):
            continue
        T = pd.concat([agg[c] for c in cs], ignore_index=True)
        for x, o in PAIRS:
            rows.append({"seed": "aggregated", "scope": label, "episodes": int(T["episodes"].sum()), **contrast(T, x, o)})
    df = pd.DataFrame(rows)
    for (sd, comp), g in df[~df["scope"].str.startswith("pooled")].groupby(["seed", "comparison"]):
        if len(g) == len(COHORTS):
            df.loc[g.index, "p_holm_cohorts"] = m3.holm(g["p_two_sided"].to_numpy())
            df.loc[g.index, "fd_p_holm_cohorts"] = m3.holm(g["fd_p_two_sided"].to_numpy())
    df.to_csv(os.path.join(OUTL, "learner_matched_contrasts.csv"), index=False)
    return df


FKEYS = [f"x{m:g}" for m in mx5.FA_MULT]


def frontier(cohort, seeds):
    meta = m3.build_cohort()[0] if cohort == "twente" else m4.build(cohort)[0]
    y2 = meta["y2"].to_numpy(); groups = meta["subject"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    u = np.random.default_rng(20261210).random(len(meta))
    subs = np.unique(groups)
    ck5 = os.path.join(mx5.OUT, cohort, "checkpoints")
    for seed in seeds:
        d_out = os.path.join(OUTL, cohort, f"seed{seed}")
        f_out = os.path.join(d_out, "frontier_terms.csv")
        if os.path.exists(f_out):
            continue
        if not all(os.path.exists(os.path.join(d_out, f"hgbdet_{s}.pkl")) for s in subs):
            log(cohort, f"seed {seed}: HGB-D scores incomplete; frontier skipped")
            continue
        allc = {}
        for s in subs:
            r = pickle.load(open(os.path.join(d_out, f"hgbdet_{s}.pkl"), "rb"))
            b = pickle.load(open(os.path.join(ck5, f"budget3_seed{seed}_{s}.pkl"), "rb"))
            te, tr_all = r["test_idx"], r["tr_all"]
            ev_tr, ev_te = m3.Ev(meta, y2, tr_all), m3.Ev(meta, y2, te)
            S_tr, S_te = mb.prepare(ev_tr, r["oof"], u[tr_all]), mb.prepare(ev_te, r["test_score"], u[te])
            cT = mb.candidates(ev_tr, S_tr, b["target"], True)
            for m, k in zip(mx5.FA_MULT, FKEYS):
                pt = mb.select(cT, b["target"], m * b["fa_budget"])
                allc.setdefault((HD, k), np.zeros(ev.n, bool))[te] = mb.cue_at(ev_te, S_te[pt["smooth"]], pt["theta_on"], pt["gap"])
                for n in (mx5.A_, mx5.H_, mx5.D_):
                    allc.setdefault((n, k), np.zeros(ev.n, bool))[te] = b["cues"][("frontier", n, k)]
        rows = []
        for (n, k), c in allc.items():
            lc = mb.light_counts(ev, c)
            rows.append(pd.DataFrame({"cohort": cohort, "subject": ev.subjects, "controller": n, "point": k,
                                      "episodes": np.asarray(lc["episodes"], float),
                                      "hours": np.asarray(lc["windows"], float) * 0.5 / 3600,
                                      "timely_lead1": np.asarray(lc["timely_lead1"], float),
                                      "fd": np.asarray(lc["fd"], float), "on_windows": np.asarray(lc["on_windows"], float)}))
        pd.concat(rows, ignore_index=True).to_csv(f_out + ".tmp", index=False)
        os.replace(f_out + ".tmp", f_out)
        log(cohort, f"seed {seed}: frontier terms written")


FPAIRS = ((mx5.H_, HD), (mx5.H_, mx5.D_), (HD, mx5.D_))


def frontier_wide(cohort, seeds):
    ps = [os.path.join(OUTL, cohort, f"seed{s}", "frontier_terms.csv") for s in seeds]
    if not all(os.path.exists(p) for p in ps):
        return None
    tabs = [pd.read_csv(p) for p in ps]
    base = tabs[0][(tabs[0].controller == mx5.H_) & (tabs[0].point == FKEYS[0])][["subject", "episodes", "hours"]].reset_index(drop=True)
    for n in (mx5.A_, mx5.H_, HD, mx5.D_):
        for k in FKEYS:
            for q in ("timely_lead1", "fd"):
                v = [t[(t.controller == n) & (t.point == k)][q].to_numpy() for t in tabs]
                base[f"{n}|{k}|{q}"] = np.mean(v, axis=0)
    return base


def frontier_summary():
    rows = []
    for tag, seeds in (("42", [42]), ("aggregated", mx5.SEEDS)):
        W = {c: frontier_wide(c, seeds) for c in COHORTS}
        scopes = [("pooled primary cohorts", mx5.POOL_OK), ("pooled independent cohorts", mx5.INDEP)]
        scopes += [(mx5.LABEL[c], (c,)) for c in COHORTS]
        for label, cs in scopes:
            if any(W[c] is None for c in cs):
                continue
            T = pd.concat([W[c] for c in cs], ignore_index=True)
            for x, o in FPAIRS:
                block = []
                for k in FKEYS:
                    r = mx5.contrast_row(f"{x} - {o}", x, o, T[f"{x}|{k}|timely_lead1"] - T[f"{o}|{k}|timely_lead1"], T["episodes"],
                                         T[f"{x}|{k}|fd"] - T[f"{o}|{k}|fd"], T["hours"], {"point": k})
                    block.append(r)
                ps = m3.holm(np.array([r["p_two_sided"] for r in block]))
                for r, p in zip(block, ps):
                    r["p_holm_budgets"] = p
                block.append(mx5.contrast_row(f"{x} - {o}", x, o,
                                              np.mean([T[f"{x}|{k}|timely_lead1"] - T[f"{o}|{k}|timely_lead1"] for k in FKEYS], axis=0),
                                              T["episodes"], np.mean([T[f"{x}|{k}|fd"] - T[f"{o}|{k}|fd"] for k in FKEYS], axis=0),
                                              T["hours"], {"point": "frontier mean (same training budget)"}))
                for r in block:
                    rows.append({"seeds": tag, "scope": label, "episodes": int(T["episodes"].sum()), **r})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTL, "learner_matched_frontier.csv"), index=False)
    return df


DECOMP = (("learner effect", HD, mx5.D_), ("target effect", mx5.H_, HD), ("total", mx5.H_, mx5.D_))
NGRID = 21


def common_support(w):
    hrs = w["hours"].sum()
    xs = {n: [w[f"{n}|{k}|fd"].sum() / hrs for k in FKEYS] for n in (mx5.D_, HD, mx5.H_)}
    lo, hi = max(min(v) for v in xs.values()), min(max(v) for v in xs.values())
    return xs, lo, hi


def at_support(w, xs, lo, hi, n):
    g = np.linspace(lo, hi, NGRID) if hi > lo else np.array([lo])
    t = np.mean([mx5.interp_counts(xs[n], [w[f"{n}|{k}|timely_lead1"].to_numpy() for k in FKEYS], x) for x in g], axis=0)
    f = np.mean([mx5.interp_counts(xs[n], [w[f"{n}|{k}|fd"].to_numpy() for k in FKEYS], x) for x in g], axis=0)
    return t, f


def decomposition():
    rows, sup, complete = [], [], {}
    for tag, seeds in (("42", [42]), ("aggregated", mx5.SEEDS)):
        W = {c: frontier_wide(c, seeds) for c in COHORTS}
        complete[tag] = all(w is not None for w in W.values())
        V = {}
        for c, w in W.items():
            if w is None:
                continue
            xs, lo, hi = common_support(w)
            r = {"seeds": tag, "cohort": mx5.LABEL[c], "common_fd_low": lo, "common_fd_high": hi, "has_support": hi >= lo}
            for n, short in ((mx5.D_, "D*"), (HD, "HGB-D"), (mx5.H_, "H")):
                r[f"{short}_fd_min"], r[f"{short}_fd_max"] = min(xs[n]), max(xs[n])
            span = max(xs[mx5.H_]) - min(xs[mx5.H_])
            r["H_range_inside_support_%"] = 100 * max(0.0, min(hi, max(xs[mx5.H_])) - max(lo, min(xs[mx5.H_]))) / span if span > 0 else np.nan
            sup.append(r)
            if hi >= lo:
                V[c] = {n: at_support(w, xs, lo, hi, n) for n in (mx5.D_, HD, mx5.H_)}
                V[c]["episodes"], V[c]["hours"] = w["episodes"].to_numpy(), w["hours"].to_numpy()
        scopes = [("pooled primary cohorts", mx5.POOL_OK), ("pooled independent cohorts", mx5.INDEP)]
        scopes += [(mx5.LABEL[c], (c,)) for c in COHORTS]
        for label, cs in scopes:
            if any(c not in V for c in cs):
                continue
            ep = np.concatenate([V[c]["episodes"] for c in cs]); hr = np.concatenate([V[c]["hours"] for c in cs])
            for step, x, o in DECOMP:
                dl = np.concatenate([V[c][x][0] - V[c][o][0] for c in cs])
                dfd = np.concatenate([V[c][x][1] - V[c][o][1] for c in cs])
                r = mx5.contrast_row(f"{x} - {o}", x, o, dl, ep, dfd, hr)
                rows.append({"seeds": tag, "scope": label, "step": step, "episodes": int(ep.sum()), **r})
    df = pd.DataFrame(rows)
    for (tag, step), g in df[~df["scope"].str.startswith("pooled")].groupby(["seeds", "step"]):
        df.loc[g.index, "p_holm_cohorts"] = m3.holm(g["p_two_sided"].to_numpy()) if complete[tag] else np.nan
    df.to_csv(os.path.join(OUTL, "learner_matched_decomposition.csv"), index=False)
    sp = pd.DataFrame(sup); sp.to_csv(os.path.join(OUTL, "learner_matched_fd_support.csv"), index=False)
    return df, sp


if __name__ == "__main__":
    if ARGS[0] == "frontier":
        frontier(ARGS[1], [int(x) for x in ARGS[2].split(",")])
    elif ARGS[0] == "summary":
        pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
        dec, sp = decomposition()
        print(sp.round(1).to_string(index=False))
        if len(dec):
            print(dec[["seeds", "scope", "step", "timely_lead1_difference_pp", "ci_low", "ci_high", "p_two_sided", "p_holm_cohorts",
                       "false_deliveries_per_h_difference"]].round(3).to_string(index=False))
        f = frontier_summary()
        if len(f):
            print(f[["seeds", "scope", "comparison", "point", "timely_lead1_difference_pp", "ci_low", "ci_high", "p_two_sided",
                     "p_holm_budgets", "false_deliveries_per_h_difference", "fd_p_two_sided"]].round(3).to_string(index=False))
        pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
        d = summary()
        print(d[["seed", "scope", "comparison", "timely_lead1_difference_pp", "ci_low", "ci_high", "p_two_sided",
                 "false_deliveries_per_h_difference", "fd_ci_low", "fd_ci_high", "fd_p_two_sided"]].round(3).to_string(index=False))
    else:
        run_cohort(ARGS[0], [int(x) for x in ARGS[1].split(",")])
