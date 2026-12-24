import os, sys, time, pickle
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
from sklearn.ensemble import HistGradientBoostingClassifier
import mx3_twente as m3
import mx4_reeval as m4
import mx5_anticipation as mx5

OUTG = os.path.join(ROOT, "results_devcheck", "g23")
G_D, G_A = "G23 detection model", "G23 anticipation model"


def log(cohort, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{cohort}] " + msg
    print(line, flush=True)
    os.makedirs(OUTG, exist_ok=True)
    with open(os.path.join(OUTG, f"run_log_{os.environ.get('COMPUTERNAME', 'host')}.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def g23_fit(subsample):
    def fit(X, y, rows, pred_idx, seed):
        tr = m3.training_rows(rows, y, seed) if subsample else rows
        Xtr, yt = np.asarray(X[tr], np.float32), y[tr]
        feats = m3.mi_rank(Xtr, yt, seed)[:m3.K_FEATS]
        w = np.where(yt == 1, len(yt) / (2 * max(yt.sum(), 1)), len(yt) / (2 * max((yt == 0).sum(), 1)))
        clf = HistGradientBoostingClassifier(random_state=seed).fit(Xtr[:, feats], yt, sample_weight=w)
        del Xtr
        P = clf.predict_proba(np.asarray(X[pred_idx], np.float32)[:, feats])
        return (P[:, list(clf.classes_).index(1)] if 1 in clf.classes_ else np.zeros(len(pred_idx))), feats
    return fit


def parts_of(cohort):
    if cohort == "twente":
        meta, sig, _, _ = m3.build_cohort()
        X = m3.features(meta, sig, "AG4")
        ck = m3.CK
        return meta, X, g23_fit(True), lambda s, p: os.path.join(ck, f"fold_AG4_pre8_seed{s}_{p}.pkl")
    meta, sig, _ = m4.build(cohort)
    X = m4.features(cohort, meta, sig, "F4")
    ck = os.path.join(m4.OUT, cohort, "checkpoints")
    return meta, X, g23_fit(False), lambda s, p: os.path.join(ck, f"fold_F4_pre8_seed{s}_{p}.pkl")


def run(cohort, seeds, only=None):
    meta, X, fit, fold_pkl = parts_of(cohort)
    y2 = meta["y2"].to_numpy(); groups = meta["subject"].to_numpy()
    y4 = m3.relabel(meta, y2)
    yu = (m3.relabel(meta, y2, 8, m4.POST_W) != 0).astype(int)
    eligible = meta["pos"].to_numpy() >= m4.CTX - 1
    y_pre = (y4 == 1).astype(int); ok_pre = eligible & np.isin(y4, [0, 1])
    subs = np.unique(groups) if only is None else (np.unique(groups)[:1] if only == ["first"] else [s for s in np.unique(groups) if str(s) in only])
    ck5 = os.path.join(mx5.OUT, cohort, "checkpoints")
    for seed in seeds:
        d_out = os.path.join(OUTG, cohort, f"seed{seed}"); os.makedirs(d_out, exist_ok=True)
        for s in subs:
            f = os.path.join(d_out, f"g23_{s}.pkl")
            if os.path.exists(f):
                continue
            t1 = time.time()
            te = np.flatnonzero(groups == s); train_pat = np.unique(groups[groups != s])
            fd, fa = fold_pkl(seed, s), os.path.join(ck5, f"fold_seed{seed}_{s}.pkl")
            d = pickle.load(open(fd, "rb")) if os.path.exists(fd) else None
            a = pickle.load(open(fa, "rb")) if os.path.exists(fa) else None
            r = {"subject": s, "test_idx": te}
            for key, y, ok, ref in (("D", yu, eligible, d), ("A", y_pre, ok_pre, a)):
                t0 = time.time()
                oof, tr_all, test, feats = mx5.nested_scores(fit, X, y, ok, groups, train_pat, te, seed)
                if d is not None:
                    assert np.array_equal(tr_all, d["tr_all"]) and np.array_equal(te, d["test_idx"])
                r[key] = {"oof": oof, "test_score": test, "feats": np.asarray(feats),
                          "feats_equal_rf": None if ref is None else bool(np.array_equal(np.asarray(feats), np.asarray(ref["feats"]))), "seconds": time.time() - t0}
            r["tr_all"] = tr_all
            pickle.dump(r, open(f + ".tmp", "wb"), protocol=4); os.replace(f + ".tmp", f)
            log(cohort, f"seed {seed} participant {s}: D {r['D']['seconds']:.0f} s (features as RF: {r['D']['feats_equal_rf']}), "
                        f"A {r['A']['seconds']:.0f} s (features as RF: {r['A']['feats_equal_rf']}), total {time.time() - t1:.0f} s")


def cues(c, seed, check=False):
    import json
    import mx_burden as mb
    from devcheck_ctl import cohort_meta, full_ev, picks, save_cues, term_table, OUTC, H_
    meta = cohort_meta(c); ev = full_ev(meta); y2 = meta["y2"].to_numpy(); subs = np.unique(meta["subject"])
    u = np.random.default_rng(20261210).random(len(meta))
    ck5 = os.path.join(mx5.OUT, c, "checkpoints")
    out = {G_D: {}, G_A: {}}; same = []
    for s in subs:
        r = pickle.load(open(os.path.join(OUTG, c, f"seed{seed}", f"g23_{s}.pkl"), "rb"))
        b = pickle.load(open(os.path.join(ck5, f"budget3_seed{seed}_{s}.pkl"), "rb"))
        te, tr = r["test_idx"], r["tr_all"]; et, ee = m3.Ev(meta, y2, tr), m3.Ev(meta, y2, te)
        assert np.array_equal(te, b["test_idx"])
        for key, name in (("D", G_D), ("A", G_A)):
            p = picks({"s": mb.prepare(et, r[key]["oof"], u[tr])}, {"s": mb.prepare(ee, r[key]["test_score"], u[te])}, et, ee, b)
            for k, v in p.items():
                out[name].setdefault(k, np.zeros(ev.n, bool))[te] = v[0]
        if check:
            h = pickle.load(open(os.path.join(ck5, f"hgb_seed{seed}_{s}.pkl"), "rb"))
            p = picks({"s": mb.prepare(et, h["oof"], u[tr])}, {"s": mb.prepare(ee, h["test_score"], u[te])}, et, ee, b)
            same.append(all(np.array_equal(v[0], b["cues"][(k[0], H_, k[1])]) for k, v in p.items()))
    T = []
    for name, cu in out.items():
        save_cues(c, seed, name, cu); T.append(term_table(ev, cu, name))
    T = pd.concat(T, ignore_index=True)
    T["c_star"] = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    T.to_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_g23.csv"), index=False)
    log(c, f"seed {seed}: G23 cues and terms written" + (f"; picks reproduce the saved H cues in {sum(same)} of {len(same)} folds" if check else ""))


def chance(c, seed):
    import json
    import mx_burden as mb
    from devcheck_ctl import cohort_meta, full_ev, load_cues, OUTC
    from devcheck_episodes import flags, weights
    import devcheck_chancecorr as cc
    d = os.path.join(OUTG, "chancecorr"); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, f"{c}_seed{seed}.npz")
    if os.path.exists(f):
        return
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
    R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    out = {}
    for k, (n, s) in enumerate(((G_D, "G23-D"), (G_A, "G23-A")), start=4):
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
    log(c, f"seed {seed}: G23 chance terms written")



def summary():
    import mx_burden as mb
    import devcheck_chancecorr as cc
    import devcheck_bca as bc
    from devcheck_ctl import cohort_meta, full_ev, load_cues, OUTC, A_, H_, HD, D_
    SEEDS = bc.SEEDS; COHS = ("twente", "tdcsfog", "defog", "fogstar", "multimodal", "daphnet")
    names = {D_: "D*", HD: "HGB-D", H_: "H", A_: "A", G_D: "G23-D", G_A: "G23-A"}
    steps = (("G23-D", "D*", "learner only, detection target"), ("HGB-D", "G23-D", "feature set, detection target"), ("HGB-D", "D*", "learner and feature set, detection target"),
             ("G23-A", "A", "learner only, pre-FoG target"), ("H", "G23-A", "feature set, pre-FoG target"), ("H", "A", "learner and feature set, pre-FoG target"))
    M = {}
    for c in COHS:
        meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
        S = []
        for sd in SEEDS:
            cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0]); o = {}
            for nm, lab in names.items():
                cu = {k[1]: v for k, v in load_cues(c, sd, nm).items() if k[0] == "burden"}
                xs = [float(v.mean()) for v in cu.values()]
                f = lambda v: np.stack([mb.false_deliveries(ev, v), np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns)])
                o[lab] = mx5.interp_counts(xs, [f(v) for v in cu.values()], cs)
            S.append(o)
        M[c] = {k: np.mean([x[k] for x in S], axis=0) for k in S[0]}
        M[c]["fogw"] = np.bincount(si, weights=ev.fog.astype(float), minlength=ns); M[c]["hours"] = np.bincount(si, minlength=ns) * 0.5 / 3600
    rows, rng = [], np.random.default_rng(2026)
    for scope, cl in (("pooled, 6 cohorts", COHS), ("defog (home)", ("defog",))):
        for x, o, lab in steps:
            X = np.concatenate([M[c][x][0] for c in cl]); O = np.concatenate([M[c][o][0] for c in cl]); n = len(X)
            B = [rng.integers(0, n, n) for _ in range(2000)]
            r = bc.bca(lambda b, X=X, O=O: X[b].sum() / max(O[b].sum(), 1e-9), B, n)
            fw = np.concatenate([M[c]["fogw"] for c in cl]); fx = np.concatenate([M[c][x][1] for c in cl]); fo = np.concatenate([M[c][o][1] for c in cl])
            g = cc.ci(fx - fo, fw / 100); hrs = np.concatenate([M[c]["hours"] for c in cl])
            rows.append({"scope": scope, "step": lab, "contrast": f"{x} vs {o}", "measure": "false-delivery ratio (BCa)", "est": r[0], "lo": r[3], "hi": r[4], "participants": n,
                         "x per h": X.sum() / hrs.sum(), "o per h": O.sum() / hrs.sum()})
            rows.append({"scope": scope, "step": lab, "contrast": f"{x} - {o}", "measure": "FoG time under the cue, pp", "est": g[0], "lo": g[1], "hi": g[2], "participants": n,
                         "x per h": 100 * fx.sum() / fw.sum(), "o per h": 100 * fo.sum() / fw.sum()})
    for sd in list(SEEDS) + ["mean"]:
        T, _ = cc.terms(cc.COH[:3], sd); ep = T["ep"] / 100
        G = {}
        for c in cc.COH[:3]:
            zs = [dict(np.load(os.path.join(OUTG, "chancecorr", f"{c}_seed{d}.npz"))) for d in (SEEDS if sd == "mean" else (sd,))]
            e = zs[0]["esi"]; ns = len(zs[0]["hours"])
            for s in ("G23-D", "G23-A"):
                for q in ("obs", "null"):
                    G.setdefault(s + q, []).append(np.mean([np.bincount(e, weights=z[f"{s}|{q}"], minlength=ns) for z in zs], axis=0))
            G.setdefault("ep", []).append(np.bincount(e, minlength=ns).astype(float))
        G = {k: np.concatenate(v) for k, v in G.items()}; keep = G["ep"] > 0; G = {k: v[keep] for k, v in G.items()}
        assert np.array_equal(G["ep"], T["ep"])
        ex = {s: T[s + "obs"] - T[s + "null"] for s in ("D*", "HGB-D", "H", "A")}
        ex.update({s: G[s + "obs"] - G[s + "null"] for s in ("G23-D", "G23-A")})
        for x, o, lab in steps:
            r = cc.row("timely starts above chance, pooled tdcsfog, DAPHNET, Multimodal", sd, f"{x} - {o}", ex[x] - ex[o], ep)
            r.update({"step": lab, "measure": "timely starts above chance, pp", "seed": sd, "participants": len(ep)}); rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "learner_feature_decomposition.csv"), index=False)
    pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    if ARGS[0] == "summary":
        summary()
    elif ARGS[0] == "cues":
        for sd in [int(x) for x in ARGS[2].split(",")]:
            cues(ARGS[1], sd, check=len(ARGS) > 3)
    elif ARGS[0] == "chance":
        for sd in [int(x) for x in ARGS[2].split(",")]:
            chance(ARGS[1], sd)
    else:
        run(ARGS[0], [int(x) for x in ARGS[1].split(",")], ARGS[2].split(",") if len(ARGS) > 2 else None)
