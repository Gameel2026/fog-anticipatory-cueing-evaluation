import os, sys, time, pickle
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
import mx3_twente as m3
import mx4_reeval as m4
import mx5_anticipation as mx5

OUTB = os.path.join(ROOT, "results_devcheck", "ablate")
CFG = {"GB": ("hgb", "base", False), "GB23D": ("hgb", "mi23", True), "RFF": ("rf", "base", True), "RFB": ("rf", "base", False)}
LABEL = {"GB": ("GB-base-D", "GB-base-A"), "GB23D": ("GB-23det-D", "GB-23det-A"), "RFF": ("RF-full-D", "RF-full-A"), "RFB": ("RF-base-D", "RF-base-A")}


def names(cfg):
    return f"{cfg} detection model", f"{cfg} anticipation model"


def log(cohort, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{cohort}] " + msg
    print(line, flush=True)
    os.makedirs(OUTB, exist_ok=True)
    with open(os.path.join(OUTB, f"run_log_{os.environ.get('COMPUTERNAME', 'host')}.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def make_fit(cfg, subsample, nbase):
    learner, sel, det = CFG[cfg]
    def fit(X, y, rows, pred_idx, seed):
        tr = m3.training_rows(rows, y, seed) if subsample else rows
        Xtr, yt = np.asarray(X[tr], np.float32), y[tr]
        if sel == "mi23":
            feats = np.r_[m3.mi_rank(Xtr[:, :nbase], yt, seed)[:m3.K_FEATS], np.arange(nbase, X.shape[1])] if det else m3.mi_rank(Xtr[:, :nbase], yt, seed)[:m3.K_FEATS]
        else:
            feats = np.arange(X.shape[1]) if det else np.arange(nbase)
        w = np.where(yt == 1, len(yt) / (2 * max(yt.sum(), 1)), len(yt) / (2 * max((yt == 0).sum(), 1)))
        if learner == "hgb":
            clf = HistGradientBoostingClassifier(random_state=seed)
        else:
            clf = RandomForestClassifier(n_estimators=m3.N_TREES, n_jobs=-1, random_state=seed)
        if learner == "hgb":
            prep = lambda A: A
        else:
            med = np.nanmedian(Xtr[:, feats], axis=0)
            med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
            prep = lambda A: np.where(np.isnan(A), med, A)
        clf.fit(prep(Xtr[:, feats]), yt, sample_weight=w)
        del Xtr
        P = clf.predict_proba(prep(np.asarray(X[pred_idx], np.float32)[:, feats]))
        return (P[:, list(clf.classes_).index(1)] if 1 in clf.classes_ else np.zeros(len(pred_idx))), feats
    return fit


def parts_of(cohort, cfg):
    if cohort == "twente":
        meta, sig, _, _ = m3.build_cohort()
        X = m3.features(meta, sig, "AG4"); ck = m3.CK
        Xh = mx5.with_det(meta, sig, X, m3.FS, [[0, 1, 2], [3, 4, 5]], os.path.join(ck, "features_DET.npy"))
        return meta, Xh, make_fit(cfg, True, X.shape[1]), lambda s, p: os.path.join(ck, f"fold_AG4_pre8_seed{s}_{p}.pkl")
    meta, sig, _ = m4.build(cohort)
    X = m4.features(cohort, meta, sig, "F4"); ck = os.path.join(m4.OUT, cohort, "checkpoints")
    Xh = mx5.with_det(meta, sig, X, m4.COHORTS[cohort]["fs"], m4.COHORTS[cohort]["groups"], os.path.join(ck, "features_DET.npy"))
    return meta, Xh, make_fit(cfg, False, X.shape[1]), lambda s, p: os.path.join(ck, f"fold_F4_pre8_seed{s}_{p}.pkl")


def run(cfg, cohort, seeds, only=None):
    meta, X, fit, fold_pkl = parts_of(cohort, cfg)
    y2 = meta["y2"].to_numpy(); groups = meta["subject"].to_numpy()
    y4 = m3.relabel(meta, y2)
    yu = (m3.relabel(meta, y2, 8, m4.POST_W) != 0).astype(int)
    eligible = meta["pos"].to_numpy() >= m4.CTX - 1
    y_pre = (y4 == 1).astype(int); ok_pre = eligible & np.isin(y4, [0, 1])
    subs = np.unique(groups)
    if only is not None:
        subs = subs[int(only.split("/")[0])::int(only.split("/")[1])] if "/" in only else subs[:1]
    for seed in seeds:
        d_out = os.path.join(OUTB, cfg, cohort, f"seed{seed}"); os.makedirs(d_out, exist_ok=True)
        for s in subs:
            f = os.path.join(d_out, f"fold_{s}.pkl")
            if os.path.exists(f):
                continue
            t1 = time.time()
            te = np.flatnonzero(groups == s); train_pat = np.unique(groups[groups != s])
            fd = fold_pkl(seed, s); d = pickle.load(open(fd, "rb")) if os.path.exists(fd) else None
            r = {"subject": s, "test_idx": te}
            for key, y, ok in (("D", yu, eligible), ("A", y_pre, ok_pre)):
                t0 = time.time()
                oof, tr_all, test, feats = mx5.nested_scores(fit, X, y, ok, groups, train_pat, te, seed)
                if d is not None:
                    assert np.array_equal(tr_all, d["tr_all"]) and np.array_equal(te, d["test_idx"])
                r[key] = {"oof": oof, "test_score": test, "nfeats": len(feats), "seconds": time.time() - t0}
            r["tr_all"] = tr_all
            pickle.dump(r, open(f + ".tmp", "wb"), protocol=4); os.replace(f + ".tmp", f)
            log(cohort, f"{cfg} seed {seed} participant {s}: D {r['D']['seconds']:.0f} s, A {r['A']['seconds']:.0f} s, features {r['D']['nfeats']}, total {time.time() - t1:.0f} s")


def cues(cfg, c, seed):
    import mx_burden as mb
    from devcheck_ctl import cohort_meta, full_ev, picks, save_cues, term_table, OUTC
    meta = cohort_meta(c); ev = full_ev(meta); y2 = meta["y2"].to_numpy(); subs = np.unique(meta["subject"])
    u = np.random.default_rng(20261210).random(len(meta))
    ck5 = os.path.join(mx5.OUT, c, "checkpoints")
    nD, nA = names(cfg); out = {nD: {}, nA: {}}
    for s in subs:
        r = pickle.load(open(os.path.join(OUTB, cfg, c, f"seed{seed}", f"fold_{s}.pkl"), "rb"))
        b = pickle.load(open(os.path.join(ck5, f"budget3_seed{seed}_{s}.pkl"), "rb"))
        te, tr = r["test_idx"], r["tr_all"]; et, ee = m3.Ev(meta, y2, tr), m3.Ev(meta, y2, te)
        assert np.array_equal(te, b["test_idx"])
        for key, name in (("D", nD), ("A", nA)):
            p = picks({"s": mb.prepare(et, r[key]["oof"], u[tr])}, {"s": mb.prepare(ee, r[key]["test_score"], u[te])}, et, ee, b)
            for k, v in p.items():
                out[name].setdefault(k, np.zeros(ev.n, bool))[te] = v[0]
    T = []
    for name, cu in out.items():
        save_cues(c, seed, name, cu); T.append(term_table(ev, cu, name))
    T = pd.concat(T, ignore_index=True)
    T["c_star"] = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    T.to_csv(os.path.join(OUTC, c, f"seed{seed}", f"terms_{cfg}.csv"), index=False)
    log(c, f"{cfg} seed {seed}: cues and terms written")


def chance(cfg, c, seed):
    import json
    import mx_burden as mb
    from devcheck_ctl import cohort_meta, full_ev, load_cues, OUTC
    from devcheck_episodes import flags, weights
    import devcheck_chancecorr as cc
    d = os.path.join(OUTB, "chancecorr", cfg); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, f"{c}_seed{seed}.npz")
    if os.path.exists(f):
        return
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
    R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    out = {}
    for k, (n, s) in enumerate(zip(names(cfg), LABEL[cfg]), start=4 + 2 * list(CFG).index(cfg) + 2):
        q = load_cues(c, seed, n); ks = [x for x in q if x[0] == "burden"]; i, j, w = weights([q[x].mean() for x in ks], cs)
        mix = [(q[ks[i]], 1 - w), (q[ks[j]], w)]
        obs = sum(wt * flags(ev, v)[1].astype(float) for v, wt in mix)
        rng = np.random.default_rng([20261215, seed, cc.COH.index(c), k]); nul = np.zeros(len(ev.es))
        for v, wt in mix:
            for _ in range(cc.NSUR):
                x = R.surrogate_values(ref, v, rng)
                nul += wt * m3.timely_flags(ev, x[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok)
        nul /= cc.NSUR
        out[s + "|obs"], out[s + "|null"] = obs, nul
        out[s + "|fd"] = sum(wt * mb.false_deliveries(ev, v) for v, wt in mix)
        out[s + "|fog"] = sum(wt * np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns) for v, wt in mix)
    out["esi"], out["hours"], out["cstar"] = esi, np.bincount(si, minlength=ns) * 0.5 / 3600, cs
    np.savez(f, **out)
    log(c, f"{cfg} seed {seed}: chance terms written")


if __name__ == "__main__":
    if ARGS[0] == "cues":
        for sd in [int(x) for x in ARGS[3].split(",")]:
            cues(ARGS[1], ARGS[2], sd)
    elif ARGS[0] == "chance":
        for sd in [int(x) for x in ARGS[3].split(",")]:
            chance(ARGS[1], ARGS[2], sd)
    else:
        for c in ARGS[1].split(","):
            run(ARGS[0], c, [int(x) for x in ARGS[2].split(",")], ARGS[3] if len(ARGS) > 3 else None)
