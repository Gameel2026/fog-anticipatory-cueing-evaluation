import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
import json
import pickle
import re
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import mx3_twente as m3
import mx4_reeval as m4
import mx_burden as mb
import mx_det

CODE_VERSION = "1.0.0"
QUICK = os.environ.get("MX5_QUICK") == "1"
SEEDS, PRIMARY_SEED = [42, 1, 2, 3, 4], 42
N_TEST_SURR = 50 if QUICK else 1000
N_FLIP = 2000 if QUICK else 100000
N_BOOT = 500 if QUICK else 5000
N_CAL, N_CAL_BOOT = (20, 300) if QUICK else (400, 2000)
CURVE = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
FA_MULT = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
A_, D_, M_ = "A anticipation controller", "D* detection model", "B-MOVE*"
H_ = "HGB anticipation controller"
CTRL = (A_, H_, D_, M_)
PAIRS = ((A_, D_), (A_, M_), (H_, A_), (H_, D_), (D_, M_))
DENSE = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)
N_INV = 20000 if QUICK else 200000
GTIME_REFS = ("R-CS", "R-J4", "R-STRAT", "R-ALIGN")
DEV, VAL = ("tdcsfog", "fogstar", "twente"), ("multimodal", "daphnet", "defog")
ORIG = ("twente", "fogstar", "tdcsfog")
POOL_OK, INDEP = ("twente", "tdcsfog", "daphnet", "multimodal"), ("multimodal", "daphnet")
OUT = os.path.join(ROOT, "results_mx5_quick" if QUICK else "results_mx5")
CTX = m3.CTX
LABEL = {"twente": "Twente (semi-free living)", "fogstar": "FoG-STAR", "tdcsfog": "tdcsfog (laboratory)",
         "multimodal": "Multimodal FoG", "daphnet": "DAPHNET", "defog": "defog (home)"}

def log(cohort, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{cohort}] " + msg
    print(line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"run_log_{platform.node()}.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")

def hgb_fit(subsample):
    def fit(X, y, rows, pred_idx, seed):
        tr = m3.training_rows(rows, y, seed) if subsample else rows
        Xtr, yt = np.asarray(X[tr], np.float32), y[tr]
        w = np.where(yt == 1, len(yt) / (2 * max(yt.sum(), 1)), len(yt) / (2 * max((yt == 0).sum(), 1)))
        clf = HistGradientBoostingClassifier(random_state=seed).fit(Xtr, yt, sample_weight=w)
        del Xtr
        P = clf.predict_proba(np.asarray(X[pred_idx], np.float32))
        return (P[:, list(clf.classes_).index(1)] if 1 in clf.classes_ else np.zeros(len(pred_idx))), None
    return fit

def with_det(meta, sig, X, fs, groups, cache):
    seg_start = m3.Ev(meta, meta["y2"].to_numpy(), np.arange(len(meta))).seg_start
    return np.hstack([np.asarray(X, np.float32), mx_det.det_features(meta, sig, X, fs, groups, seg_start, cache)])

def cohort_parts(cohort):
    if cohort == "twente":
        meta, sig, segeps, info = m3.build_cohort()
        X = m3.features(meta, sig, "AG4")
        ck = m3.CK
        X_h = with_det(meta, sig, X, m3.FS, [[0, 1, 2], [3, 4, 5]], os.path.join(ck, "features_DET.npy"))
        return {"meta": meta, "sig": sig, "X": X, "fit": m3.fit_predict, "fit_h": hgb_fit(True), "X_h": X_h,
                "run_pkl": lambda s: os.path.join(ck, f"run_AG4_pre8_seed{s}.pkl"),
                "fold_pkl": lambda s, p: os.path.join(ck, f"fold_AG4_pre8_seed{s}_{p}.pkl"),
                "refs": os.path.join(m3.OUT, "refs_primary.json"), "move": "registered"}
    meta, sig, info = m4.build(cohort)
    X = m4.features(cohort, meta, sig, "F4")
    ck = os.path.join(m4.OUT, cohort, "checkpoints")
    X_h = with_det(meta, sig, X, m4.COHORTS[cohort]["fs"], m4.COHORTS[cohort]["groups"], os.path.join(ck, "features_DET.npy"))
    return {"meta": meta, "sig": sig, "X": X, "fit": m4.fit_predict, "fit_h": hgb_fit(False), "X_h": X_h,
            "run_pkl": lambda s: os.path.join(ck, f"run_F4_pre8_seed{s}.pkl"),
            "fold_pkl": lambda s, p: os.path.join(ck, f"fold_F4_pre8_seed{s}_{p}.pkl"),
            "refs": os.path.join(m4.OUT, cohort, "refs_primary.json"),
            "move": "train" if cohort == "fogstar" else None}

def nested_scores(fit, X, y, rows_ok, groups, train_pat, test_idx, seed):
    tr_all = np.flatnonzero(np.isin(groups, train_pat))
    oof = np.zeros(len(y), np.float32)
    pats = np.array(sorted(train_pat))
    for a, bb in GroupKFold(3).split(pats, groups=pats):
        rows = np.flatnonzero(np.isin(groups, pats[a]) & rows_ok)
        pred = np.flatnonzero(np.isin(groups, pats[bb]))
        oof[pred], _ = fit(X, y, rows, pred, seed)
    rows = np.flatnonzero(np.isin(groups, train_pat) & rows_ok)
    test, feats = fit(X, y, rows, test_idx, seed)
    return oof[tr_all], tr_all, test, feats

def anticipation_point(ev_tr, oof, target):
    cand = []
    for th in m3.GRID:
        cue = ev_tr.hyst(oof, *th)
        cand.append((th, float(cue.mean()), m3.fast_metrics(ev_tr, cue, m3.SELECT_MERGED)["timely_lead1_%"]))
    ok = [c for c in cand if c[1] <= target + 1e-12]
    if not ok:
        return min(cand, key=lambda c: (c[1], -c[0][0]))
    return sorted(ok, key=lambda c: (-c[2], c[1], -c[0][0]))[0]

def run_seed(cohort, parts, seed):
    meta, X, fit = parts["meta"], parts["X"], parts["fit"]
    y2 = meta["y2"].to_numpy()
    y4 = m3.relabel(meta, y2)
    groups = meta["subject"].to_numpy()
    eligible = meta["pos"].to_numpy() >= CTX - 1
    y_pre = (y4 == 1).astype(int)
    ok_pre = eligible & np.isin(y4, [0, 1])
    y_move = m3.move_target(meta) if parts["move"] == "train" else None
    ok_move = eligible & (y2 != 2)
    ck = os.path.join(OUT, cohort, "checkpoints")
    os.makedirs(ck, exist_ok=True)
    n = len(meta)
    cue_a = np.zeros(n, bool)
    cue_h = np.zeros(n, bool)
    cue_m = np.zeros(n, bool) if y_move is not None else None
    choices = []
    for s in np.unique(groups):
        fck = os.path.join(ck, f"fold_seed{seed}_{s}.pkl")
        if os.path.exists(fck):
            res = pickle.load(open(fck, "rb"))
        else:
            t0 = time.time()
            te = np.flatnonzero(groups == s)
            train_pat = np.unique(groups[groups != s])
            dres = pickle.load(open(parts["fold_pkl"](seed, s), "rb"))
            ev_tr = m3.Ev(meta, y2, dres["tr_all"])
            target = float(ev_tr.hyst(dres["oof"], *dres["th"]).mean())
            oof, tr_all, test, feats = nested_scores(fit, X, y_pre, ok_pre, groups, train_pat, te, seed)
            assert np.array_equal(tr_all, dres["tr_all"])
            th, on_oof, lead_oof = anticipation_point(ev_tr, oof, target)
            th = tuple(float(v) for v in th)
            res = {"subject": s, "test_idx": te, "test_score": test, "oof": oof, "th": th, "target_cue_on": target,
                   "oof_cue_on": on_oof, "oof_timely_lead1_%": lead_oof, "feats": feats}
            if y_move is not None:
                moof, _, mtest, _ = nested_scores(fit, X, y_move, ok_move, groups, train_pat, te, seed)
                on = [float(ev_tr.hyst(moof, *g).mean()) for g in m3.GRID]
                j = int(np.argmin(np.abs(np.array(on) - target)))
                res.update({"move_score": mtest, "th_move": tuple(float(v) for v in m3.GRID[j]),
                            "move_oof_cue_on": on[j]})
            res["seconds"] = time.time() - t0
            pickle.dump(res, open(fck, "wb"), protocol=4)
            log(cohort, f"seed {seed} patient {s}: {res['seconds']:.0f} s, A operating point {th}, "
                        f"target cue-on {target:.3f}")
        hck = os.path.join(ck, f"hgb_seed{seed}_{s}.pkl")
        if os.path.exists(hck):
            hres = pickle.load(open(hck, "rb"))
        else:
            t0 = time.time()
            te = np.flatnonzero(groups == s)
            train_pat = np.unique(groups[groups != s])
            dres = pickle.load(open(parts["fold_pkl"](seed, s), "rb"))
            ev_tr = m3.Ev(meta, y2, dres["tr_all"])
            target = float(ev_tr.hyst(dres["oof"], *dres["th"]).mean())
            hoof, tr_all, htest, _ = nested_scores(parts["fit_h"], parts["X_h"], y_pre, ok_pre, groups, train_pat, te, seed)
            assert np.array_equal(tr_all, dres["tr_all"])
            hth, hon, hlead = anticipation_point(ev_tr, hoof, target)
            hres = {"subject": s, "test_idx": te, "test_score": htest, "oof": hoof, "th": tuple(float(v) for v in hth),
                    "target_cue_on": target, "oof_cue_on": hon, "oof_timely_lead1_%": hlead, "seconds": time.time() - t0}
            pickle.dump(hres, open(hck, "wb"), protocol=4)
            log(cohort, f"seed {seed} patient {s}: HGB {hres['seconds']:.0f} s, operating point {hres['th']}")
        te = res["test_idx"]
        ev_te = m3.Ev(meta, y2, te)
        cue_a[te] = ev_te.hyst(res["test_score"], *res["th"])
        cue_h[te] = ev_te.hyst(hres["test_score"], *hres["th"])
        if cue_m is not None:
            cue_m[te] = ev_te.hyst(res["move_score"], *res["th_move"])
        choices.append({k: (str(v) if isinstance(v, (tuple, list, np.ndarray)) else v)
                        for k, v in res.items() if k not in ("test_idx", "test_score", "oof", "move_score")})
    d_out = pickle.load(open(parts["run_pkl"](seed), "rb"))
    cues = {"A anticipation controller": cue_a, H_: cue_h, "D detection controller": d_out["cues"]["controller"]}
    if parts["move"] == "registered":
        cues["B-MOVE"] = d_out["cues"]["move"]
    elif cue_m is not None:
        cues["B-MOVE"] = cue_m
    cues["A or D (combined cue)"] = cue_a | d_out["cues"]["controller"]
    return cues, pd.DataFrame(choices)

def hypotheses(cohort, parts, cues, seed, rng):
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    rows = []
    ref = json.load(open(parts["refs"]))["primary_reference"].get("timely_lead1_%")
    if ref is None:
        rows.append({"hypothesis": "A1 vs chance", "comparison": "no eligible chance reference", "p_raw": np.nan})
    else:
        refs = m4.FastRefs(ev, meta["act_ref"].to_numpy(),
                           meta["element"].to_numpy() if "element" in meta else None)
        obs, mu, q95, p = refs.test(ref, cues["A anticipation controller"], N_TEST_SURR, rng)["timely_lead1_%"]
        rows.append({"hypothesis": "A1 vs chance", "comparison": f"A vs {ref}", "observed": obs,
                     "reference_mean": mu, "reference_95th": q95, "difference": obs - mu, "p_raw": p})
    hours = ev.counts(cues["A anticipation controller"])["windows"].to_numpy() * 0.5 / 3600
    for h, x, other in (("A2 vs detection controller", "A anticipation controller", "D detection controller"),
                        ("A3 vs B-MOVE", "A anticipation controller", "B-MOVE"),
                        ("H2 HGB vs detection controller", H_, "D detection controller"),
                        ("H3 HGB vs A", H_, "A anticipation controller")):
        if other not in cues:
            continue
        cx, co = ev.counts(cues[x]), ev.counts(cues[other])
        r = contrast_row(f"{x} - {other}", x, other, (cx["timely_lead1"] - co["timely_lead1"]).to_numpy(), cx["episodes"].to_numpy(),
                         (cx["false_deliveries_2 s"] - co["false_deliveries_2 s"]).to_numpy(), hours)
        rows.append({"hypothesis": h, "comparison": f"{x} - {other}, timely lead >= 1 s (pp), two-sided", "observed": r["timely_lead1_difference_pp"],
                     "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_raw": r["p_two_sided"]})
    df = pd.DataFrame(rows)
    df.insert(0, "cohort", LABEL[cohort])
    df["seed"] = seed
    return df

def lead_distribution(meta, cues):
    y2 = meta["y2"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    rows = []
    for name, cue in cues.items():
        bk = np.where(ev.back >= 0, cue[np.maximum(ev.back, 0)], False)
        on, streak, new = m3.onset_state(ev, bk)
        for L in range(1, m3.PRE_W + 2):
            lab = f"{L * 0.5:.1f} s" if L <= m3.PRE_W else f">= {L * 0.5:.1f} s"
            rows.append({"controller": name, "lead": lab, "episodes": int((on & new & ((streak == L) if L <= m3.PRE_W else (streak >= L))).sum())})
        rows.append({"controller": name, "lead": "carry-over run (not counted)", "episodes": int((on & ~new & (streak <= m3.PRE_W)).sum())})
        rows.append({"controller": name, "lead": "not on before onset", "episodes": int((ev.has_pre & ~on).sum())})
    return pd.DataFrame(rows)

def stage_run(cohort, seeds=SEEDS, parts=None):
    parts = parts or cohort_parts(cohort)
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    d = os.path.join(OUT, cohort)
    os.makedirs(d, exist_ok=True)
    for seed in seeds:
        if not os.path.exists(parts["run_pkl"](seed)):
            log(cohort, f"seed {seed}: detection-controller run not found; skipped")
            continue
        t0 = time.time()
        rng = np.random.default_rng(seed + 5000)
        cues, choices = run_seed(cohort, parts, seed)
        choices.pipe(m3.save, os.path.join(d, f"choices_seed{seed}.csv"))
        mt, per = m3.metrics_table(meta, y2, cues, f"seed {seed}")
        mt.insert(0, "cohort", LABEL[cohort])
        mt.pipe(m3.save, os.path.join(d, f"metrics_seed{seed}.csv"))
        per.pipe(m3.save, os.path.join(d, f"per_patient_seed{seed}.csv"))
        hyp = hypotheses(cohort, parts, cues, seed, rng)
        hyp.pipe(m3.save, os.path.join(d, f"hypotheses_seed{seed}.csv"))
        rows = []
        ev = m3.Ev(meta, y2, np.arange(len(meta)))
        log(cohort, f"seed {seed}: " + m3.carryover_report(ev, cues))
        for name, cue in cues.items():
            c = ev.counts(cue)
            for m in ("coverage_%", "timely_lead1_%", "cue_on_%", "false_deliveries_per_h"):
                th, lo, hi = m4.metric_bca(c, m, rng, N_BOOT)
                rows.append({"controller": name, "metric": m, "estimate": th, "ci_low": lo, "ci_high": hi})
        cd = ev.counts(cues["D detection controller"])
        k = "false_deliveries_2 s"
        for lab, x in (("A - D", "A anticipation controller"), ("HGB - D", H_)):
            cx = ev.counts(cues[x])
            th, _, p2, lo, hi = mb.invert((cx[k] - cd[k]).to_numpy(), cx["windows"].to_numpy() * 0.5 / 3600, mc=N_INV)
            rows.append({"controller": lab, "metric": "false_deliveries_per_h difference (sign-flip inversion, two-sided)",
                         "estimate": th, "ci_low": lo, "ci_high": hi, "p_two_sided": p2})
        pd.DataFrame(rows).pipe(m3.save, os.path.join(d, f"intervals_seed{seed}.csv"))
        lead_distribution(meta, cues).pipe(m3.save, os.path.join(d, f"lead_distribution_seed{seed}.csv"))
        if seed == PRIMARY_SEED:
            ev_all = m3.Ev(meta, y2, np.arange(len(meta)))
            heavy = pd.Series(ev_all.esubj).value_counts().index[:3].tolist()
            keep = np.flatnonzero(~meta["subject"].isin(heavy).to_numpy())
            m2 = meta.iloc[keep].reset_index(drop=True)
            t = m3.metrics_table(m2, y2[keep], {k: v[keep] for k, v in cues.items()},
                                 f"without patients {heavy}")[0]
            t.insert(0, "cohort", LABEL[cohort])
            t.pipe(m3.save, os.path.join(d, "secondary_without_heaviest_seed42.csv"))
        json.dump({"code_version": CODE_VERSION, "cohort": cohort, "seed": seed, "minutes": (time.time() - t0) / 60,
                   "machine": platform.node(), "platform": platform.platform(), "cpus": os.cpu_count(),
                   "python": sys.version.split()[0]},
                  open(os.path.join(d, f"runtime_seed{seed}.json"), "w"), indent=2)
        log(cohort, f"seed {seed} done: " + "; ".join(f"{r.hypothesis}: p={r.p_raw:.4g}" for r in hyp.itertuples()))

def oof_only(fit, X, y, rows_ok, groups, train_pat, seed):
    tr_all = np.flatnonzero(np.isin(groups, train_pat))
    oof = np.zeros(len(y), np.float32)
    pats = np.array(sorted(train_pat))
    for a, bb in GroupKFold(3).split(pats, groups=pats):
        rows = np.flatnonzero(np.isin(groups, pats[a]) & rows_ok)
        pred = np.flatnonzero(np.isin(groups, pats[bb]))
        oof[pred], _ = fit(X, y, rows, pred, seed)
    return oof[tr_all]

def fold_targets(t2, d_target):
    t = {"primary": t2, "d_target": d_target}
    t.update({f"{c:.2f}": c for c in CURVE})
    t.update({f"T2{o:+d}": float(np.clip(t2 + o / 100, 0.005, 0.95)) for o in DENSE})
    return t

def budget_fold(cohort, parts, seed, s, u):
    ck = os.path.join(OUT, cohort, "checkpoints")
    fck = os.path.join(ck, f"budget3_seed{seed}_{s}.pkl")
    if os.path.exists(fck):
        return pickle.load(open(fck, "rb"))
    t0 = time.time()
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    groups = meta["subject"].to_numpy()
    a = pickle.load(open(os.path.join(ck, f"fold_seed{seed}_{s}.pkl"), "rb"))
    h = pickle.load(open(os.path.join(ck, f"hgb_seed{seed}_{s}.pkl"), "rb"))
    d = pickle.load(open(parts["fold_pkl"](seed, s), "rb"))
    tr_all, te = d["tr_all"], a["test_idx"]
    assert np.array_equal(h["test_idx"], te)
    ev_tr, ev_te = m3.Ev(meta, y2, tr_all), m3.Ev(meta, y2, te)
    d_oof_cue = ev_tr.hyst(d["oof"], *d["th"])
    d_target, fa_budget = float(d_oof_cue.mean()), mb.fa_rate(ev_tr, d_oof_cue)
    t2 = float(ev_tr.zone.mean())
    scores = {A_: (a["oof"], a["test_score"]), H_: (h["oof"], h["test_score"]), D_: (d["oof"], d["test_score"])}
    if parts["move"] is not None:
        mtest = d["move_score"] if parts["move"] == "registered" else a["move_score"]
        mck = os.path.join(ck, f"move_oof_seed{seed}_{s}.npy")
        if os.path.exists(mck):
            moof = np.load(mck)
        else:
            eligible = meta["pos"].to_numpy() >= CTX - 1
            train_pat = np.unique(groups[groups != s])
            moof = oof_only(parts["fit"], parts["X"], m3.move_target(meta), eligible & (y2 != 2), groups,
                            train_pat, seed)
            np.save(mck, moof)
        scores[M_] = (moof, mtest)
    targets = fold_targets(t2, d_target)
    res = {"subject": s, "test_idx": te, "target": t2, "d_target": d_target, "fa_budget": fa_budget,
           "targets": targets, "points": {}, "cues": {}}
    for name, (oof, test) in scores.items():
        S_tr, S_te = mb.prepare(ev_tr, oof, u[tr_all]), mb.prepare(ev_te, test, u[te])
        cT = mb.candidates(ev_tr, S_tr, t2, True)
        picks = [("burden", "primary", mb.select(cT, t2, None)), ("dual", "primary", mb.select(cT, t2, fa_budget))]
        picks += [("frontier", f"x{m:g}", mb.select(cT, t2, m * fa_budget)) for m in FA_MULT]
        picks += [("burden", k, mb.select(mb.candidates(ev_tr, S_tr, t, False), t, None))
                  for k, t in targets.items() if k != "primary"]
        for variant, key, pt in picks:
            pt = dict(pt, family="score")
            res["points"][(variant, name, key)] = pt
            res["cues"][(variant, name, key)] = mb.cue_at(ev_te, S_te[pt["smooth"]], pt["theta_on"], pt["gap"])
    res["seconds"] = time.time() - t0
    pickle.dump(res, open(fck, "wb"), protocol=4)
    log(cohort, f"budget seed {seed} patient {s}: {res['seconds']:.0f} s, T2 target cue-on {t2:.3f} "
                f"(D's cue-on {d_target:.3f}), false-delivery budget {fa_budget:.1f}/h")
    return res

def contrast_row(label, x, o, d_lead, episodes, d_fd, hours, extra=None):
    est, p1, p2, lo, hi = mb.invert(d_lead, np.asarray(episodes, float) / 100, mc=N_INV)
    fest, _, fp2, flo, fhi = mb.invert(d_fd, hours, mc=N_INV)
    return {"comparison": label, "x": x, "o": o, "timely_lead1_difference_pp": est, "ci_low": lo, "ci_high": hi,
            "p_two_sided": p2, "p_one_sided_greater": p1, "false_deliveries_per_h_difference": fest,
            "fd_ci_low": flo, "fd_ci_high": fhi, "fd_p_two_sided": fp2, **(extra or {})}

def equal_cueon(ev, allc, folds, names, n_total):
    bkeys = [k[2] for k in allc if k[0] == "burden" and k[1] == names[0]]
    c_star = float(sum(f["target"] * len(f["test_idx"]) for f in folds) / n_total)
    hours = np.bincount(mb._index(ev)[0], minlength=len(ev.subjects)) * 0.5 / 3600
    terms = pd.DataFrame({"subject": ev.subjects, "hours": hours})
    single = []
    for n in names:
        lc = [mb.light_counts(ev, allc[("burden", n, k)]) for k in bkeys]
        if "episodes" not in terms:
            terms["episodes"] = lc[0]["episodes"]
        xs = [float(c["on_windows"].sum() / c["windows"].sum()) for c in lc]
        for q in ("timely_lead1", "detected", "fd", "on_windows"):
            terms[f"{n}|{q}"] = mb_interp(xs, [c[q] for c in lc], c_star)
        single.append({"controller": n, "equal_realised_cue_on_%": 100 * c_star,
                       "interpolated_cue_on_%": 100 * terms[f"{n}|on_windows"].sum() / lc[0]["windows"].sum(),
                       "lowest_realised_cue_on_%": 100 * min(xs), "highest_realised_cue_on_%": 100 * max(xs),
                       "inside_range": bool(min(xs) <= c_star <= max(xs)),
                       "timely_lead1_%": 100 * terms[f"{n}|timely_lead1"].sum() / max(terms["episodes"].sum(), 1),
                       "coverage_%": 100 * terms[f"{n}|detected"].sum() / max(terms["episodes"].sum(), 1),
                       "false_deliveries_per_h": terms[f"{n}|fd"].sum() / hours.sum()})
    return c_star, terms, pd.DataFrame(single)

def mb_interp(xs, counts, x):
    return interp_counts(xs, [np.asarray(c, float) for c in counts], x)

def eq_contrasts(terms, names):
    rows = []
    for x, o in PAIRS:
        if x in names and o in names:
            rows.append(contrast_row(f"{x} - {o}", x, o, terms[f"{x}|timely_lead1"] - terms[f"{o}|timely_lead1"],
                                     terms["episodes"], terms[f"{x}|fd"] - terms[f"{o}|fd"], terms["hours"]))
    return pd.DataFrame(rows)

def budget_tests(parts, ev, cues, rng, eq_terms=None):
    ref = json.load(open(parts["refs"]))["primary_reference"].get("timely_lead1_%")
    refs = None if ref is None else m4.FastRefs(ev, parts["meta"]["act_ref"].to_numpy(),
                                                parts["meta"]["element"].to_numpy() if "element" in parts["meta"] else None)
    cnt = {n: mb.light_counts(ev, c) for n, c in cues.items()}
    hours = cnt[A_]["windows"] * 0.5 / 3600
    rows = []
    for x, h1, tests, g in ((A_, "A1 vs chance", (("A2 vs detection model", D_), ("A3 vs movement model", M_)), rng),
                            (H_, "H1 HGB vs chance", (("H2 HGB vs detection model", D_), ("H3 HGB vs A", A_)),
                             np.random.default_rng(20261214))):
        if refs is None:
            rows.append({"hypothesis": h1, "comparison": "no eligible chance reference", "p_raw": np.nan})
        else:
            obs, mu, q95, p = refs.test(ref, cues[x], N_TEST_SURR, g)["timely_lead1_%"]
            rows.append({"hypothesis": h1, "comparison": f"{'A' if x == A_ else 'HGB'} vs {ref} (one-sided)",
                         "observed": obs, "reference_mean": mu, "reference_95th": q95, "difference": obs - mu, "p_raw": p})
        for h, other in tests:
            if other not in cues:
                continue
            if eq_terms is None:
                r = contrast_row(f"{x} - {other}", x, other, cnt[x]["timely_lead1"] - cnt[other]["timely_lead1"],
                                 cnt[x]["episodes"], cnt[x]["fd"] - cnt[other]["fd"], hours)
                basis = "at the operating points"
            else:
                r = contrast_row(f"{x} - {other}", x, other, eq_terms[f"{x}|timely_lead1"] - eq_terms[f"{other}|timely_lead1"],
                                 eq_terms["episodes"], eq_terms[f"{x}|fd"] - eq_terms[f"{other}|fd"], eq_terms["hours"])
                basis = "at equal realised held-out cue-on"
            rows.append({"hypothesis": h, "comparison": f"{x} - {other}, timely lead >= 1 s (pp), {basis}, two-sided",
                         "observed": r["timely_lead1_difference_pp"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                         "ci_level": 0.95, "p_raw": r["p_two_sided"],
                         "false_deliveries_per_h_difference": r["false_deliveries_per_h_difference"],
                         "fd_ci_low": r["fd_ci_low"], "fd_ci_high": r["fd_ci_high"]})
    return rows

def frontier_vs_chance(parts, ev, allc, names, keys, rng):
    ref = json.load(open(parts["refs"]))["primary_reference"].get("timely_lead1_%")
    if ref is None:
        return pd.DataFrame([{"controller": n, "test": "no eligible chance reference"} for n in names])
    meta = parts["meta"]
    refs = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    seeds = rng.integers(0, 2 ** 31, N_TEST_SURR)
    rows = []
    for n in names:
        obs = np.array([m3.fast_metrics(ev, allc[("frontier", n, k)])["timely_lead1_%"] for k in keys])
        V = np.array([[refs._metrics(refs.surrogate_values(ref, allc[("frontier", n, k)], np.random.default_rng(sd)))["timely_lead1_%"]
                       for k in keys] for sd in seeds])
        mu = V.mean(0)
        so, null = (obs - mu).mean(), (V - mu).mean(1)
        pk = np.array([(1 + int((V[:, j] >= obs[j]).sum())) / (1 + len(seeds)) for j in range(len(keys))])
        rows.append({"controller": n, "point": "frontier mean", "reference": ref, "observed": obs.mean(), "chance": mu.mean(),
                     "excess": so, "p_one_sided": (1 + int((null >= so).sum())) / (1 + len(seeds)), "p_holm_across_budgets": np.nan})
        for j, k in enumerate(keys):
            rows.append({"controller": n, "point": k, "reference": ref, "observed": obs[j], "chance": mu[j],
                         "excess": obs[j] - mu[j], "p_one_sided": pk[j], "p_holm_across_budgets": m3.holm(pk)[j]})
    return pd.DataFrame(rows)

def interp_counts(xs, counts, x):
    o = np.argsort(xs)
    xs, counts = np.asarray(xs)[o], np.asarray(counts)[o]
    x = float(np.clip(x, xs[0], xs[-1]))
    j = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    w = 0.0 if xs[j + 1] == xs[j] else (x - xs[j]) / (xs[j + 1] - xs[j])
    return (1 - w) * counts[j] + w * counts[j + 1]

def stage_budget(cohort, seeds=SEEDS, parts=None):
    parts = parts or cohort_parts(cohort)
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    groups = meta["subject"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    u = np.random.default_rng(20261210).random(len(meta))
    d = os.path.join(OUT, cohort)
    for seed in seeds:
        ck = os.path.join(d, "checkpoints")
        if not all(os.path.exists(os.path.join(ck, f"{p}_seed{seed}_{s}.pkl")) for s in np.unique(groups) for p in ("fold", "hgb")):
            log(cohort, f"budget seed {seed}: A or HGB checkpoints missing; skipped")
            continue
        t0 = time.time()
        rng = np.random.default_rng(seed + 7000)
        folds = [budget_fold(cohort, parts, seed, s, u) for s in np.unique(groups)]
        keys = list(folds[0]["cues"])
        allc = {k: np.zeros(len(meta), bool) for k in keys}
        for f in folds:
            for k in keys:
                allc[k][f["test_idx"]] = f["cues"][k]
        pd.DataFrame([{"subject": f["subject"], "variant": k[0], "controller": k[1], "target": k[2],
                       "target_cue_on": f["targets"][k[2]] if k[0] == "burden" else f["target"],
                       "t2_target_cue_on": f["target"], "d_cue_on": f["d_target"],
                       "false_delivery_budget_per_h": (f["fa_budget"] if k[0] == "dual" else
                                                       float(k[2][1:]) * f["fa_budget"] if k[0] == "frontier" else np.nan),
                       **f["points"][k]}
                      for f in folds for k in keys]).pipe(m3.save, os.path.join(d, f"budget_points_seed{seed}.csv"))
        names = [n for n in CTRL if any(k[1] == n for k in keys)]
        d_reg = pickle.load(open(parts["run_pkl"](seed), "rb"))["cues"]["controller"]
        c_star, terms, single = equal_cueon(ev, allc, folds, names, len(meta))
        terms.pipe(m3.save, os.path.join(d, f"equal_cueon_patient_terms_seed{seed}.csv"))
        single.insert(0, "cohort", LABEL[cohort])
        single.pipe(m3.save, os.path.join(d, f"equal_cueon_controllers_seed{seed}.csv"))
        eqc = eq_contrasts(terms, names)
        eqc.insert(0, "cohort", LABEL[cohort])
        eqc.pipe(m3.save, os.path.join(d, f"equal_cueon_contrasts_seed{seed}.csv"))
        log(cohort, f"seed {seed}: equal realised cue-on {100 * c_star:.2f}%; " + "; ".join(
            f"{r.comparison}: {r.timely_lead1_difference_pp:+.2f} pp [{r.ci_low:+.2f}, {r.ci_high:+.2f}], p {r.p_two_sided:.3g}"
            for r in eqc.itertuples()))
        if not single["inside_range"].all():
            log(cohort, f"seed {seed}: WARNING equal cue-on outside a controller's curve: "
                        f"{single.loc[~single.inside_range, 'controller'].tolist()}")
        log_parts = []
        for variant in ("burden", "dual"):
            prim = {k[1]: v for k, v in allc.items() if k[0] == variant and k[2] == "primary"}
            table = dict(prim)
            table["D detection controller (registered operating point)"] = d_reg
            mt, per = m3.metrics_table(meta, y2, table, f"seed {seed}, {variant}")
            mt.insert(0, "cohort", LABEL[cohort])
            mt.pipe(m3.save, os.path.join(d, f"{variant}_metrics_seed{seed}.csv"))
            per.pipe(m3.save, os.path.join(d, f"{variant}_per_patient_seed{seed}.csv"))
            cnt = pd.DataFrame({n: mb.light_counts(ev, c)["timely_lead1"] for n, c in prim.items()})
            cnt.insert(0, "episodes", mb.light_counts(ev, prim[A_])["episodes"])
            cnt.insert(0, "subject", ev.subjects)
            cnt.pipe(m3.save, os.path.join(d, f"{variant}_patient_counts_seed{seed}.csv"))
            hyp = pd.DataFrame(budget_tests(parts, ev, prim, rng, terms if variant == "burden" else None))
            hyp.insert(0, "cohort", LABEL[cohort])
            hyp["seed"] = seed
            hyp.pipe(m3.save, os.path.join(d, f"hypotheses_{variant}_seed{seed}.csv"))
            log_parts.append(f"{variant}: " + "; ".join(f"{r.hypothesis} p={r.p_raw:.4g}" for r in hyp.itertuples()))
        if seed == PRIMARY_SEED:
            log(cohort, f"seed {seed} burden primary: " + m3.carryover_report(ev, {nm: allc[("burden", nm, "primary")] for nm in names}))
            prim = {n: allc[("burden", n, "primary")] for n in names}
            iv = pd.DataFrame(mb.calibrated_intervals(ev, prim, [], rng, reps=N_CAL, n_cal=N_CAL_BOOT, n_boot=N_BOOT))
            iv.insert(0, "cohort", LABEL[cohort])
            iv.pipe(m3.save, os.path.join(d, "burden_intervals_seed42.csv"))
            fkeys = [f"x{m:g}" for m in FA_MULT]
            frontier_vs_chance(parts, ev, allc, [n for n in (A_, H_) if n in names], fkeys,
                               np.random.default_rng(90000)).pipe(m3.save, os.path.join(d, "frontier_vs_chance_seed42.csv"))
            bkeys = [k[2] for k in keys if k[0] == "burden" and k[1] == A_]
            hours = mb.light_counts(ev, prim[A_])["windows"] * 0.5 / 3600
            for variant, pts in (("burden", bkeys), ("frontier", fkeys)):
                rows, lc, xv, pcount = [], {}, {}, {}
                for n in names:
                    for key in pts:
                        c = allc[(variant, n, key)]
                        lc[(n, key)] = mb.light_counts(ev, c)
                        xv[(n, key)] = float(c.mean()) if variant == "burden" else \
                            float(lc[(n, key)]["fd"].sum() / (lc[(n, key)]["windows"].sum() * 0.5 / 3600))
                        pcount[f"{n} | {key}"] = lc[(n, key)]["timely_lead1"]
                        rows.append({"controller": n, "point": key, **m3.pooled(ev.counts(c))})
                tab = pd.DataFrame(rows)
                tab.insert(0, "cohort", LABEL[cohort])
                tab.pipe(m3.save, os.path.join(d, f"{'burden_curve' if variant == 'burden' else 'frontier'}_seed42.csv"))
                pc = pd.DataFrame(pcount)
                pc.insert(0, "episodes", lc[(names[0], pts[0])]["episodes"])
                pc.insert(0, "subject", ev.subjects)
                pc.pipe(m3.save, os.path.join(d, f"{variant}_points_patient_counts_seed42.csv"))
                ep = lc[(names[0], pts[0])]["episodes"]
                trows = []
                for x, o in PAIRS:
                    if x not in names or o not in names:
                        continue
                    for key in pts:
                        trows.append(contrast_row(f"{x} - {o}", x, o, lc[(x, key)]["timely_lead1"] - lc[(o, key)]["timely_lead1"], ep,
                                                  lc[(x, key)]["fd"] - lc[(o, key)]["fd"], hours, {"point": key}))
                    if variant == "frontier":
                        trows.append(contrast_row(f"{x} - {o}", x, o,
                                                  np.mean([lc[(x, k)]["timely_lead1"] - lc[(o, k)]["timely_lead1"] for k in pts], axis=0), ep,
                                                  np.mean([lc[(x, k)]["fd"] - lc[(o, k)]["fd"] for k in pts], axis=0), hours, {"point": "mean"}))
                        xs = [xv[(o, k)] for k in pts]
                        lead = np.mean([lc[(x, k)]["timely_lead1"] - interp_counts(xs, [lc[(o, kk)]["timely_lead1"] for kk in pts], xv[(x, k)])
                                        for k in pts], axis=0)
                        fd = np.mean([lc[(x, k)]["fd"] - interp_counts(xs, [lc[(o, kk)]["fd"] for kk in pts], xv[(x, k)]) for k in pts], axis=0)
                        trows.append(contrast_row(f"{x} - {o} at {x}'s held-out false-delivery rate ({o} interpolated, held at its last point beyond its range)",
                                                  x, o, lead, ep, fd, hours, {"point": "mean"}))
                pd.DataFrame(trows).pipe(m3.save, os.path.join(d, f"{'burden_curve' if variant == 'burden' else 'frontier'}_tests_seed42.csv"))
        log(cohort, f"budget seed {seed} done ({(time.time() - t0) / 60:.1f} min): " + " | ".join(log_parts))

def stage_gtime(cohort, parts=None, reps=None, ns=None):
    parts = parts or cohort_parts(cohort)
    meta = parts["meta"]
    reps, ns = reps or (5 if QUICK else 100), ns or (20 if QUICK else 200)
    if "element" not in meta:
        log(cohort, "G-TIME positive control skipped: no protocol element column")
        return None
    ev = m3.Ev(meta, meta["y2"].to_numpy(), np.arange(len(meta)))
    refs = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy())
    el = meta["element"].to_numpy()
    st = ev.first | np.r_[True, el[1:] != el[:-1]]
    ist = np.flatnonzero(st)
    inst = np.cumsum(st) - 1
    off = np.minimum(np.arange(ev.n) - ist[inst], 239)
    subj = pd.factorize(ev.subj)[0]
    P = subj.max() + 1
    on = np.zeros(ev.n, bool)
    on[ev.es] = True
    W, O = np.zeros((P, 240)), np.zeros((P, 240))
    np.add.at(W, (subj, off), 1)
    np.add.at(O, (subj, off), on)
    hz = ((O.sum(0) - O + 0.5) / (W.sum(0) - W + 1))[subj, np.minimum(off + 4, 239)]
    rng = np.random.default_rng(777)

    def gen(c):
        s = np.flatnonzero(rng.random(ev.n) < np.minimum(1, c * hz))
        e = np.minimum(s + rng.geometric(1 / 6.0, len(s)), ev.seg_start[s] + ev.seg_len[s])
        dd = np.zeros(ev.n + 1, int)
        np.add.at(dd, s, 1)
        np.add.at(dd, e, -1)
        return np.cumsum(dd)[:-1] > 0
    lo, hi = 0.01, 200.0
    for _ in range(30):
        c = np.sqrt(lo * hi)
        lo, hi = (c, hi) if gen(c).mean() < 0.30 else (lo, c)
    rows = []
    for rep in range(reps):
        cue = gen(c)
        obs = m3.fast_metrics(ev, cue)["timely_lead1_%"]
        for r in GTIME_REFS:
            if r == "R-ALIGN" and refs.al is None:
                continue
            v = np.array([refs._metrics(refs.surrogate_values(r, cue, np.random.default_rng(5000 + rep * ns + i)))["timely_lead1_%"]
                          for i in range(ns)])
            rows.append({"cohort": LABEL[cohort], "rep": rep, "reference": r, "observed": obs, "chance": v.mean(),
                         "p": (1 + int((v >= obs).sum())) / (1 + ns), "cue_on_%": 100 * cue.mean()})
    dfr = pd.DataFrame(rows)
    d = os.path.join(OUT, cohort)
    os.makedirs(d, exist_ok=True)
    dfr.pipe(m3.save, os.path.join(d, "gtime_positive_control_reps.csv"))
    g = dfr.groupby("reference").agg(observed=("observed", "mean"), chance=("chance", "mean"), cue_on=("cue_on_%", "mean"),
                                     reject_rate=("p", lambda x: (x <= 0.05).mean()), reps=("rep", "nunique")).reset_index()
    g.insert(0, "cohort", LABEL[cohort])
    g.pipe(m3.save, os.path.join(d, "gtime_positive_control.csv"))
    log(cohort, "G-TIME positive control (protocol-timing-only cue; share of reps declared above chance at p<=0.05): " +
        "; ".join(f"{r.reference} {r.reject_rate:.2f}" for r in g.itertuples()))
    return g

def used_ref(text):
    m = re.search(r"vs (R-[A-Z0-9]+)", str(text))
    return m.group(1) if m else None

def chance_row(refs, ref, cue, rng, who):
    if ref is None:
        return {"comparison": "no eligible chance reference", "observed": np.nan, "reference_mean": np.nan,
                "reference_95th": np.nan, "difference": np.nan, "p_raw": np.nan}
    obs, mu, q95, p = refs.test(ref, cue, N_TEST_SURR, rng)["timely_lead1_%"]
    return {"comparison": f"{who} vs {ref} (one-sided)", "observed": obs, "reference_mean": mu, "reference_95th": q95,
            "difference": obs - mu, "p_raw": p}

def put(df, hyp, row):
    i = df.index[df.hypothesis == hyp]
    if len(i):
        for k, v in row.items():
            df.loc[i[0], k] = v

def stage_chance(cohort, seeds=SEEDS, parts=None):
    parts = parts or cohort_parts(cohort)
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    groups = meta["subject"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    ref = json.load(open(parts["refs"]))["primary_reference"].get("timely_lead1_%")
    refs = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    d = os.path.join(OUT, cohort)
    ck = os.path.join(d, "checkpoints")
    subs = np.unique(groups)

    def load(name, keep_name):
        f, keep = os.path.join(d, name), os.path.join(d, keep_name)
        if not os.path.exists(f):
            return None, f
        if m3.rule_of(f) != m3.RULE:
            log(cohort, f"{name} was not written under the {m3.RULE} timely rule; rerun the stage that writes it; skipped")
            return None, f
        m3.fresh_copy(f, keep)
        return pd.read_csv(keep), f
    for seed in seeds:
        done = []
        df, f = load(f"hypotheses_seed{seed}.csv", f"hypotheses_seed{seed}_nullonly.csv")
        if df is not None and all(os.path.exists(os.path.join(ck, f"fold_seed{seed}_{s}.pkl")) for s in subs):
            if used_ref(df.loc[df.hypothesis == "A1 vs chance", "comparison"].iloc[0]) != ref:
                cue = np.zeros(ev.n, bool)
                for s in subs:
                    r = pickle.load(open(os.path.join(ck, f"fold_seed{seed}_{s}.pkl"), "rb"))
                    cue[r["test_idx"]] = m3.Ev(meta, y2, r["test_idx"]).hyst(r["test_score"], *r["th"])
                row = chance_row(refs, ref, cue, np.random.default_rng(seed + 5000), "A")
                row["comparison"] = row["comparison"].replace(" (one-sided)", "")
                put(df, "A1 vs chance", row)
                done.append(f"first rule A1 p={row['p_raw']:.4g}")
            df.pipe(m3.save, f)
        if all(os.path.exists(os.path.join(ck, f"budget3_seed{seed}_{s}.pkl")) for s in subs):
            folds = [pickle.load(open(os.path.join(ck, f"budget3_seed{seed}_{s}.pkl"), "rb")) for s in subs]
            rng = np.random.default_rng(seed + 7000)
            for variant in ("burden", "dual"):
                df, f = load(f"hypotheses_{variant}_seed{seed}.csv", f"hypotheses_{variant}_seed{seed}_nullonly.csv")
                if df is None:
                    continue
                for x, h, who, g in ((A_, "A1 vs chance", "A", rng), (H_, "H1 HGB vs chance", "HGB", np.random.default_rng(20261214))):
                    rows_h = df.loc[df.hypothesis == h, "comparison"]
                    if not len(rows_h) or used_ref(rows_h.iloc[0]) == ref:
                        continue
                    cue = np.zeros(ev.n, bool)
                    for fo in folds:
                        cue[fo["test_idx"]] = fo["cues"][(variant, x, "primary")]
                    row = chance_row(refs, ref, cue, g, who)
                    put(df, h, row)
                    done.append(f"{variant} {h.split()[0]} p={row['p_raw']:.4g}")
                df.pipe(m3.save, f)
            if seed == PRIMARY_SEED:
                fr, f = load("frontier_vs_chance_seed42.csv", "frontier_vs_chance_seed42_nullonly.csv")
                if fr is not None and "reference" in fr and (fr["reference"] != ref).any():
                    allc = {}
                    for fo in folds:
                        for k, c in fo["cues"].items():
                            if k[0] == "frontier":
                                allc.setdefault(k, np.zeros(ev.n, bool))[fo["test_idx"]] = c
                    names = [n for n in (A_, H_) if any(k[1] == n for k in allc)]
                    frontier_vs_chance(parts, ev, allc, names, [f"x{m:g}" for m in FA_MULT],
                                       np.random.default_rng(90000)).pipe(m3.save, f)
                    done.append("frontier vs chance")
        log(cohort, f"chance seed {seed} (reference {ref}): " + ("; ".join(done) if done else "references unchanged"))

ZONES = ((8, 6), (4, 6), (12, 6), (8, 3), (8, 9))

def zone_of(ev, pre, post):
    z = np.zeros(ev.n, bool)
    end = ev.seg_start + ev.seg_len
    for s, t in zip(ev.es, ev.ee):
        z[max(ev.seg_start[s], s - pre):min(end[s], t + post)] = True
    return z

def stage_context(cohort, parts=None, seed=PRIMARY_SEED):
    parts = parts or cohort_parts(cohort)
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    groups = meta["subject"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    d = os.path.join(OUT, cohort)
    ck = os.path.join(d, "checkpoints")
    folds = [pickle.load(open(os.path.join(ck, f"budget3_seed{seed}_{s}.pkl"), "rb")) for s in np.unique(groups)]
    allc = {}
    for f in folds:
        for k, c in f["cues"].items():
            if k[0] == "burden" and k[1] in (A_, H_, D_):
                allc.setdefault(k, np.zeros(ev.n, bool))[f["test_idx"]] = c
    names = [n for n in (A_, H_, D_) if any(k[1] == n for k in allc)]
    c_star = float(sum(f["target"] * len(f["test_idx"]) for f in folds) / len(meta))
    si = mb._index(ev)[0]
    hours = np.bincount(si, minlength=len(ev.subjects)) * 0.5 / 3600
    nonfog = np.bincount(si, weights=(~ev.fog).astype(float), minlength=len(ev.subjects)) * 0.5 / 3600
    xs = {n: [] for n in names}
    keys = {n: [k[2] for k in allc if k[1] == n] for n in names}
    for n in names:
        xs[n] = [float(allc[("burden", n, k)].mean()) for k in keys[n]]
    terms, rows, crow = [], [], []
    for pre, post in ZONES:
        lab = f"pre {pre / 2:g} s, post {post / 2:g} s"
        zone = zone_of(ev, pre, post)
        t = pd.DataFrame({"subject": ev.subjects, "hours": hours, "nonfog_hours": nonfog, "zone": lab})
        for n in names:
            t[f"{n}|fd"] = mb_interp(xs[n], [mb.false_deliveries(ev, allc[("burden", n, k)], zone) for k in keys[n]], c_star)
            rows.append({"cohort": LABEL[cohort], "zone": lab, "controller": n, "equal_realised_cue_on_%": 100 * c_star,
                         "false_deliveries_per_h": t[f"{n}|fd"].sum() / hours.sum(),
                         "false_deliveries_per_nonfog_h": t[f"{n}|fd"].sum() / nonfog.sum()})
        for x, o in PAIRS:
            if x in names and o in names:
                est, _, p2, lo, hi = mb.invert(t[f"{x}|fd"] - t[f"{o}|fd"], hours, mc=N_INV)
                crow.append({"cohort": LABEL[cohort], "zone": lab, "comparison": f"{x} - {o}", "false_deliveries_per_h_difference": est,
                             "ci_low": lo, "ci_high": hi, "p_two_sided": p2})
        terms.append(t)
    pd.concat(terms).pipe(m3.save, os.path.join(d, f"tolerance_zone_terms_seed{seed}.csv"))
    pd.DataFrame(rows).pipe(m3.save, os.path.join(d, f"tolerance_zone_controllers_seed{seed}.csv"))
    pd.DataFrame(crow).pipe(m3.save, os.path.join(d, f"tolerance_zone_contrasts_seed{seed}.csv"))
    ref = {"continuous cueing (always on)": np.ones(ev.n, bool), "ideal detector (cue on FoG windows)": ev.fog.copy(),
           "ideal anticipator (cue from 4 s before onset to episode end)": zone_of(ev, m3.PRE_W, 0)}
    ctx = []
    for nm, cue in ref.items():
        lc = mb.light_counts(ev, cue)
        ctx.append({"cohort": LABEL[cohort], "cue": nm, "cue_on_%": 100 * cue.mean(),
                    "timely_lead1_%": 100 * lc["timely_lead1"].sum() / max(lc["episodes"].sum(), 1),
                    "coverage_%": 100 * lc["detected"].sum() / max(lc["episodes"].sum(), 1),
                    "false_deliveries_per_h": lc["fd"].sum() / hours.sum(), "false_deliveries_per_nonfog_h": lc["fd"].sum() / nonfog.sum()})
    base = m3.read_merged(os.path.join(d, f"equal_cueon_controllers_seed{seed}.csv"))
    for r in rows[:len(names)]:
        b = base[base.controller == r["controller"]].iloc[0]
        ctx.append({"cohort": LABEL[cohort], "cue": f"{r['controller']} at equal realised cue-on", "cue_on_%": 100 * c_star,
                    "timely_lead1_%": b["timely_lead1_%"], "coverage_%": b["coverage_%"],
                    "false_deliveries_per_h": r["false_deliveries_per_h"], "false_deliveries_per_nonfog_h": r["false_deliveries_per_nonfog_h"]})
    fr = os.path.join(d, f"frontier_seed{seed}.csv")
    if os.path.exists(fr):
        F = m3.read_merged(fr)
        cols = [k for k in ("cue_on_%", "timely_lead1_%", "coverage_%", "false_deliveries_per_h", "false_deliveries_per_nonfog_h") if k in F]
        for i, r in F[F.point.isin(["x1", "x1.5", "x2"]) & F.controller.isin(names)].iterrows():
            ctx.append({"cohort": LABEL[cohort], "cue": f"{r['controller']} on the frontier, false-delivery budget {r['point']}",
                        **{k: r[k] for k in cols}})
    cx = pd.DataFrame(ctx)
    cx.pipe(m3.save, os.path.join(d, f"false_delivery_context_seed{seed}.csv"))
    log(cohort, f"context seed {seed}: tolerance-zone and false-delivery context written; " + "; ".join(
        f"{r['zone']}: {r['comparison'].split(' ')[0]}-{r['comparison'].split(' - ')[1].split(' ')[0]} {r['false_deliveries_per_h_difference']:+.1f}/h"
        for r in crow if r["comparison"].startswith(H_) and A_ in r["comparison"]))
    return cx

def stage_zones_pooled(seed=PRIMARY_SEED):
    tabs = [m3.read_merged(f) for c in POOL_OK for f in [os.path.join(OUT, c, f"tolerance_zone_terms_seed{seed}.csv")] if os.path.exists(f)]
    if len(tabs) < len(POOL_OK):
        return None
    T = pd.concat(tabs, ignore_index=True)
    rows = []
    for z, g in T.groupby("zone", sort=False):
        for x, o in ((H_, A_), (A_, D_), (H_, D_)):
            est, _, p2, lo, hi = mb.invert(g[f"{x}|fd"] - g[f"{o}|fd"], g["hours"], mc=N_INV)
            rows.append({"zone": z, "comparison": f"{x} - {o}", "false_deliveries_per_h_difference": est, "ci_low": lo, "ci_high": hi,
                         "p_two_sided": p2})
    df = pd.DataFrame(rows)
    df.pipe(m3.save, os.path.join(OUT, f"pooled_tolerance_zone_seed{seed}.csv"))
    return df

def pooled_rows(cohorts, label, x, o, seed=PRIMARY_SEED):
    tabs = [m3.read_merged(f) for c in cohorts for f in [os.path.join(OUT, c, f"equal_cueon_patient_terms_seed{seed}.csv")]
            if os.path.exists(f)]
    if len(tabs) < len(cohorts) or any(f"{x}|timely_lead1" not in t or f"{o}|timely_lead1" not in t for t in tabs):
        return {"scope": label, "comparison": f"{x} - {o}", "note": "missing cohorts or controllers"}
    T = pd.concat(tabs, ignore_index=True)
    r = contrast_row(f"{x} - {o}", x, o, T[f"{x}|timely_lead1"] - T[f"{o}|timely_lead1"], T["episodes"],
                     T[f"{x}|fd"] - T[f"{o}|fd"], T["hours"])
    return {"scope": label, "cohorts": ", ".join(cohorts), "patients": int(((T["episodes"] > 0) | (T["hours"] > 0)).sum()),
            "episodes": int(T["episodes"].sum()), **r}

def stage_pooled(seed=PRIMARY_SEED):
    rows = [pooled_rows(POOL_OK, "primary: cohorts with measurable pre-model bound", H_, A_, seed),
            pooled_rows(INDEP, "secondary: cohorts not used to choose HGB", H_, A_, seed)]
    rows += [pooled_rows((c,), f"secondary: {LABEL[c]}", H_, A_, seed) for c in LABEL]
    rows += [pooled_rows(ORIG, "A family, original cohorts", A_, D_, seed),
             pooled_rows(POOL_OK, "cohorts with measurable pre-model bound", A_, D_, seed),
             pooled_rows(POOL_OK, "cohorts with measurable pre-model bound", H_, D_, seed)]
    df = pd.DataFrame(rows)
    df.insert(0, "seed", seed)
    df.pipe(m3.save, os.path.join(OUT, f"pooled_equal_cueon_seed{seed}.csv"))
    return df

def holm_family(name, cohorts=ORIG, prefix="A"):
    rows = []
    for c in cohorts:
        f = os.path.join(OUT, c, f"{name}_seed{PRIMARY_SEED}.csv")
        if not os.path.exists(f):
            sys.exit(f"seed-42 results of '{c}' are missing; run that cohort first.")
        rows.append(m3.read_merged(f))
    df = pd.concat(rows, ignore_index=True)
    df = df[df["hypothesis"].str.startswith(prefix)].reset_index(drop=True)
    ok = df["p_raw"].notna()
    df["p_holm"] = m3.holm(df["p_raw"].fillna(1.0).to_numpy())
    df.loc[~ok, "p_holm"] = np.nan
    df["result"] = np.where(df["p_holm"] <= 0.05, "supported", np.where(ok, "not supported", "not tested"))
    return df

def stage_final():
    df = holm_family("hypotheses_burden")
    df.pipe(m3.save, os.path.join(OUT, "hypotheses_all_cohorts_seed42.csv"))
    print(df[["cohort", "hypothesis", "observed", "ci_low", "ci_high", "p_raw", "p_holm", "result"]].to_string(index=False))
    holm_family("hypotheses_dual").pipe(m3.save, os.path.join(OUT, "hypotheses_dual_all_cohorts_seed42.csv"))
    holm_family("hypotheses").pipe(m3.save, os.path.join(OUT, "hypotheses_first_operating_rule_all_cohorts_seed42.csv"))
    have = tuple(c for c in LABEL if os.path.exists(os.path.join(OUT, c, f"hypotheses_burden_seed{PRIMARY_SEED}.csv")))
    hh = holm_family("hypotheses_burden", have, "H")
    hh.pipe(m3.save, os.path.join(OUT, "hypotheses_hgb_all_cohorts_seed42.csv"))
    print(hh[["cohort", "hypothesis", "observed", "ci_low", "ci_high", "p_raw", "p_holm", "result"]].to_string(index=False))
    gt = [m3.read_merged(f) for c in LABEL for f in [os.path.join(OUT, c, "gtime_positive_control.csv")] if os.path.exists(f)]
    if gt:
        pd.concat(gt).pipe(m3.save, os.path.join(OUT, "gtime_positive_control_all.csv"))
    print(stage_pooled().to_string(index=False))
    zp = stage_zones_pooled()
    if zp is not None:
        print(zp.to_string(index=False))
    pd.concat([stage_pooled(sd) for sd in SEEDS]).pipe(m3.save, os.path.join(OUT, "pooled_equal_cueon_all_seeds.csv"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="all", choices=["all", "run", "budget", "gtime", "context", "chance", "pooled", "final"])
    ap.add_argument("--cohort", choices=list(LABEL))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    if not seeds or any(x not in SEEDS for x in seeds):
        sys.exit(f"--seeds must be a subset of {SEEDS}")
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "final":
        stage_final()
        sys.exit(0)
    if a.stage == "pooled":
        for sd in seeds:
            print(stage_pooled(sd).to_string(index=False))
        sys.exit(0)
    if not a.cohort:
        sys.exit("--cohort is required")
    log(a.cohort, f"stage {a.stage} started, seeds {seeds} (code version {CODE_VERSION}{', QUICK TEST' if QUICK else ''}) on {platform.node()}")
    parts = cohort_parts(a.cohort)
    if a.stage == "gtime":
        stage_gtime(a.cohort, parts)
    elif a.stage == "context":
        stage_context(a.cohort, parts)
    elif a.stage == "chance":
        stage_chance(a.cohort, seeds, parts)
    else:
        for seed in seeds:
            if a.stage in ("all", "run"):
                stage_run(a.cohort, [seed], parts)
            if a.stage in ("all", "budget"):
                stage_budget(a.cohort, [seed], parts)
        if a.stage == "all" and PRIMARY_SEED in seeds:
            stage_gtime(a.cohort, parts)
    log(a.cohort, f"stage {a.stage} finished, seeds {seeds}")
