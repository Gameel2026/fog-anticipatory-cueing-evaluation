import os, sys, time, pickle
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import mx3_twente as m3
import mx4_reeval as m4
import mx5_anticipation as mx5
import mx_burden as mb

OUTS = os.path.join(ROOT, "results_devcheck", "seed_aggregated")
COHORTS = ("twente", "tdcsfog", "defog", "fogstar", "multimodal", "daphnet")
NAMES = (mx5.A_, mx5.H_)
REPS = 400


def log(cohort, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{cohort}] " + msg
    print(line, flush=True)
    os.makedirs(OUTS, exist_ok=True)
    with open(os.path.join(OUTS, f"run_log_{os.environ.get('COMPUTERNAME', 'host')}.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def lead1_eps(R, v):
    ev = R.ev
    bk = v[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok
    return m3.timely_flags(ev, bk)


def bracket(xs, x):
    o = np.argsort(xs)
    s = np.asarray(xs)[o]
    x = float(np.clip(x, s[0], s[-1]))
    j = int(np.clip(np.searchsorted(s, x) - 1, 0, len(s) - 2))
    w = 0.0 if s[j + 1] == s[j] else (x - s[j]) / (s[j + 1] - s[j])
    return o[j], o[j + 1], w


def excess(cohort, seeds):
    parts = mx5.cohort_parts(cohort)
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy(); groups = meta["subject"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    subs = np.unique(groups)
    pidx = np.searchsorted(ev.subjects, ev.esubj)
    per = lambda flags: np.bincount(pidx[flags], minlength=len(ev.subjects)).astype(float)
    ck5 = os.path.join(mx5.OUT, cohort, "checkpoints")
    for seed in seeds:
        f_out = os.path.join(OUTS, cohort, f"excess_terms_seed{seed}.csv")
        if os.path.exists(f_out):
            continue
        if not all(os.path.exists(os.path.join(ck5, f"budget3_seed{seed}_{s}.pkl")) for s in subs):
            log(cohort, f"seed {seed}: burden checkpoints missing; skipped")
            continue
        t0 = time.time()
        folds = [pickle.load(open(os.path.join(ck5, f"budget3_seed{seed}_{s}.pkl"), "rb")) for s in subs]
        c_star = float(sum(f["target"] * len(f["test_idx"]) for f in folds) / ev.n)
        terms = pd.DataFrame({"subject": ev.subjects})
        for n in NAMES:
            keys = [k[2] for k in folds[0]["cues"] if k[0] == "burden" and k[1] == mx5.A_]
            cues = {}
            for k in keys:
                c = np.zeros(ev.n, bool)
                for fo in folds:
                    c[fo["test_idx"]] = fo["cues"][("burden", n, k)]
                cues[k] = c
            xs = [float(cues[k].mean()) for k in keys]
            i0, i1, w = bracket(xs, c_star)
            out = {}
            for tag, i in (("lo", i0), ("hi", i1)):
                cue = cues[keys[i]]
                obs = lead1_eps(R, cue[R.need])
                lc = mb.light_counts(ev, cue)
                assert np.allclose(per(obs), np.asarray(lc["timely_lead1"], float))
                dl = ev.deliveries(cue, mb.GAP_W)
                st = dl & ~(np.r_[False, dl[:-1]] & ~ev.first)
                rid = np.cumsum(st) * dl
                L = np.bincount(rid[dl], minlength=int(st.sum()) + 1)
                short = obs & (L[rid[np.maximum(ev.es - 1, 0)]] <= 4)
                rng = np.random.default_rng(seed * 1000 + 17 + (0 if n == mx5.A_ else 500) + (0 if tag == "lo" else 1))
                ch = np.zeros(len(ev.subjects))
                for _ in range(REPS):
                    ch += per(lead1_eps(R, R.surrogate_values("R-CS", cue, rng)))
                out[tag] = {"timely": per(obs), "chance": ch / REPS, "short": per(short)}
            for q in ("timely", "chance", "short"):
                terms[f"{n}|{q}"] = (1 - w) * out["lo"][q] + w * out["hi"][q]
            terms[f"{n}|excess"] = terms[f"{n}|timely"] - terms[f"{n}|chance"]
        ref = pd.read_csv(os.path.join(mx5.OUT, cohort, f"equal_cueon_patient_terms_seed{seed}.csv"))
        for n in NAMES:
            assert np.allclose(ref[f"{n}|timely_lead1"].to_numpy(), terms[f"{n}|timely"].to_numpy())
        terms.insert(1, "episodes", ref["episodes"].to_numpy()); terms.insert(2, "hours", ref["hours"].to_numpy())
        os.makedirs(os.path.dirname(f_out), exist_ok=True)
        terms.to_csv(f_out + ".tmp", index=False); os.replace(f_out + ".tmp", f_out)
        log(cohort, f"seed {seed}: excess terms done in {(time.time() - t0) / 60:.1f} min")


def seed_mean(paths, cols):
    tabs = [pd.read_csv(p) for p in paths]
    for t in tabs[1:]:
        assert np.array_equal(t["subject"].to_numpy(), tabs[0]["subject"].to_numpy())
        assert np.allclose(t["episodes"].to_numpy(), tabs[0]["episodes"].to_numpy())
    out = tabs[0][["subject", "episodes", "hours"]].copy()
    for c in cols:
        out[c] = np.mean([t[c].to_numpy() for t in tabs], axis=0)
    return out


def row(T, label, kind, x, o, a, b, fd=True):
    est, p1, p2, lo, hi = mb.invert((T[a] - T[b]).to_numpy(), T["episodes"].to_numpy(float) / 100, mc=mx5.N_INV)
    r = {"scope": label, "analysis": kind, "comparison": f"{x} - {o}", "episodes": int(T["episodes"].sum()),
         "timely_difference_pp": est, "ci_low": lo, "ci_high": hi, "p_two_sided": p2}
    if fd:
        fe, _, fp2, flo, fhi = mb.invert((T[f"{x}|fd"] - T[f"{o}|fd"]).to_numpy(), T["hours"].to_numpy(float), mc=mx5.N_INV)
        r.update({"fd_difference_per_h": fe, "fd_ci_low": flo, "fd_ci_high": fhi, "fd_p_two_sided": fp2})
    return r


def summary():
    rows, desc = [], []
    seeds = mx5.SEEDS
    A, H = mx5.A_, mx5.H_
    agg = {}
    for c in COHORTS:
        cols = [f"{n}|{q}" for n in (A, H, mx5.D_) for q in ("timely_lead1", "fd", "detected", "on_windows")]
        agg[c] = seed_mean([os.path.join(mx5.OUT, c, f"equal_cueon_patient_terms_seed{s}.csv") for s in seeds], cols)
        agg[c].insert(0, "cohort", c)
    exc = {}
    for c in COHORTS:
        ps = [os.path.join(OUTS, c, f"excess_terms_seed{s}.csv") for s in seeds]
        if all(os.path.exists(p) for p in ps):
            exc[c] = seed_mean(ps, [f"{n}|{q}" for n in (A, H) for q in ("timely", "chance", "excess", "short")])
    scopes = [("pooled primary cohorts", mx5.POOL_OK), ("pooled independent cohorts", mx5.INDEP)]
    scopes += [(mx5.LABEL[c], (c,)) for c in COHORTS]
    for label, cs in scopes:
        T = pd.concat([agg[c] for c in cs], ignore_index=True)
        rows.append(row(T, label, "seed-aggregated timely_lead1", H, A, f"{H}|timely_lead1", f"{A}|timely_lead1"))
        if all(c in exc for c in cs):
            E = pd.concat([exc[c] for c in cs], ignore_index=True)
            rows.append(row(E, label, "seed-aggregated excess over own R-CS", H, A, f"{H}|excess", f"{A}|excess", fd=False))
            for n in (A, H):
                desc.append({"scope": label, "controller": n, "timely_%": 100 * E[f"{n}|timely"].sum() / E["episodes"].sum(),
                             "own_R-CS_chance_%": 100 * E[f"{n}|chance"].sum() / E["episodes"].sum(),
                             "excess_pp": 100 * E[f"{n}|excess"].sum() / E["episodes"].sum(),
                             "timely_hits_from_runs_le_2s_%": 100 * E[f"{n}|short"].sum() / max(E[f"{n}|timely"].sum(), 1e-9)})
    df = pd.DataFrame(rows)
    for kind in df["analysis"].unique():
        k = (df["analysis"] == kind) & ~df["scope"].str.startswith("pooled")
        df.loc[k, "p_holm_cohorts"] = m3.holm(df.loc[k, "p_two_sided"].to_numpy())
        if "fd_p_two_sided" in df and df.loc[k, "fd_p_two_sided"].notna().all():
            df.loc[k, "fd_p_holm_cohorts"] = m3.holm(df.loc[k, "fd_p_two_sided"].to_numpy())
    df.to_csv(os.path.join(OUTS, "seed_aggregated_contrasts.csv"), index=False)
    pd.DataFrame(desc).to_csv(os.path.join(OUTS, "excess_descriptives.csv"), index=False)
    return df, pd.DataFrame(desc)


if __name__ == "__main__":
    if ARGS[0] == "summary":
        pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
        d, e = summary()
        print(d.round(4).to_string(index=False)); print(e.round(2).to_string(index=False))
    else:
        excess(ARGS[0], [int(x) for x in ARGS[1].split(",")])
