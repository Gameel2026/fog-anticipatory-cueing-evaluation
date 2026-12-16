import os, time, pickle
from devcheck_ctl import ARGS, np, pd, m3, mx5, mb, Parallel, delayed, HD, H_, OUTC, FKEYS, cohort_meta, full_ev, fold_scores, save_cues, term_table
from devcheck_hybrid2 import View, cands
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

W = os.environ.get("STACK_W") == "prefog"
ST = "Stacked H + HGB-D (Pre-FoG = FoG weight)" if W else "Stacked H + HGB-D"
TAG = "stackw" if W else "stack"


def lagged(x, seg, k):
    i = np.arange(len(x)); j = np.maximum(i - k, seg)
    return x - x[j]


def feats(h, d, seg):
    return np.column_stack([h, d, lagged(h, seg, 2), lagged(h, seg, 4), lagged(d, seg, 2), lagged(d, seg, 4)])


def wts(y4):
    return np.select([y4 == 0, y4 == 1, y4 == 2], [0.5 / max((y4 == 0).sum(), 1), 0.25 / max((y4 == 1).sum(), 1), 0.25 / max((y4 == 2).sum(), 1)]) * len(y4)


def fit_apply(Xa, ya, Xb, y4=None):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-12
    if y4 is None:
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit((Xa - mu) / sd, ya)
    else:
        m = LogisticRegression(C=1.0, max_iter=1000).fit((Xa - mu) / sd, ya, sample_weight=wts(y4))
    return m.decision_function((Xb - mu) / sd), m.coef_[0] / sd


def meta_scores(f, et, ee, meta, tr, te):
    y4 = m3.relabel(meta, meta["y2"].to_numpy()); ok = meta["pos"].to_numpy() >= mx5.CTX - 1
    Xt, Xe = feats(f[H_][0], f[HD][0], et.seg_start), feats(f[H_][1], f[HD][1], ee.seg_start)
    y = np.isin(y4[tr], (1, 2)).astype(int); use = ok[tr] & np.isin(y4[tr], (0, 1, 2)); g = meta["subject"].to_numpy()[tr]
    q = y4[tr]; z = (lambda k: q[k]) if W else (lambda k: None)
    test, coef = fit_apply(Xt[use], y[use], Xe, z(use)); oof = np.zeros(len(tr))
    pats = np.unique(g)
    for a, b in GroupKFold(3).split(pats, groups=pats):
        A, B = np.isin(g, pats[a]), np.isin(g, pats[b])
        oof[B] = fit_apply(Xt[A & use], y[A & use], Xt[B], z(A & use))[0]
    return oof, test, coef


def fold(c, seed, s, meta, u):
    f = fold_scores(c, seed, s); y2 = meta["y2"].to_numpy(); b, tr, te = f["b"], f["tr"], f["te"]
    assert not np.isin(te, tr).any()
    et, ee = m3.Ev(meta, y2, tr), m3.Ev(meta, y2, te); vt, ve = View(et), View(ee)
    oof, test, coef = meta_scores(f, et, ee, meta, tr, te)
    St, Se = mb.prepare(et, oof, u[tr]), mb.prepare(ee, test, u[te]); C = cands(vt, St, [(k, t, k == "primary") for k, t in b["targets"].items()], "stack")
    q = {("burden", k): mb.select(C[k], t, None) for k, t in b["targets"].items()}; q.update({("frontier", k): mb.select(C["primary"], b["targets"]["primary"], m * b["fa_budget"]) for m, k in zip(mx5.FA_MULT, FKEYS)})
    return s, te, {k: np.packbits(ve.cue(Se[p["smooth"]], p["theta_on"], max(p["theta_on"] - p["gap"], 0.0))) for k, p in q.items()}, b["target"], coef


def run(c, seed, jobs):
    t0 = time.time(); meta = cohort_meta(c); ev = full_ev(meta); subs = np.unique(meta["subject"]); u = np.random.default_rng(20261210).random(len(meta)); d = os.path.join(OUTC, c, f"seed{seed}"); ck = os.path.join(d, TAG); os.makedirs(ck, exist_ok=True)

    def one(s):
        p = os.path.join(ck, f"{s}.pkl")
        if not os.path.exists(p):
            pickle.dump(fold(c, seed, s, meta, u), open(p + ".tmp", "wb"), protocol=4); os.replace(p + ".tmp", p)
        return pickle.load(open(p, "rb"))
    R = Parallel(n_jobs=jobs)(delayed(one)(s) for s in subs); Z = {k: np.zeros(ev.n, bool) for k in R[0][2]}
    for _, te, o, _, _ in R:
        for k in Z:
            Z[k][te] = np.unpackbits(o[k], count=len(te)).astype(bool)
    save_cues(c, seed, ST, Z); T = term_table(ev, Z, ST); T["c_star"] = sum(t * len(te) for _, te, _, t, _ in R) / ev.n; T.to_csv(os.path.join(d, f"terms_{TAG}.csv"), index=False)
    pd.DataFrame([r[4] for r in R], columns=["H", "HGB-D", "dH 1 s", "dH 2 s", "dHGB-D 1 s", "dHGB-D 2 s"]).assign(subject=[r[0] for r in R]).to_csv(os.path.join(d, f"{TAG}_coefficients.csv"), index=False)
    print(time.strftime("%H:%M:%S"), c, seed, f"stacking done, {time.time() - t0:.0f} s", flush=True)


def selftest(c):
    meta = cohort_meta(c); y2 = meta["y2"].to_numpy(); s = np.unique(meta["subject"])[1]; f = fold_scores(c, 42, s); tr, te = f["tr"], f["te"]; et = m3.Ev(meta, y2, tr)
    X = feats(f[H_][0], f[HD][0], et.seg_start); st = np.flatnonzero(et.first)
    print("slopes are 0 at every segment start:", bool(np.all(X[st, 2:] == 0)))
    seg = et.seg_start; i = np.arange(len(seg)); ok = np.all(seg[np.maximum(i - 4, seg)] == seg)
    print("lagged windows stay inside the segment:", bool(ok))
    print("test rows not in training rows:", not np.isin(te, tr).any())
    y4 = m3.relabel(meta, y2); y = np.isin(y4[tr], (1, 2)).astype(int); use = (meta["pos"].to_numpy() >= mx5.CTX - 1)[tr] & np.isin(y4[tr], (0, 1, 2))
    a = fit_apply(X[use][:, :1], y[use], X[:, :1])[0]; print("H-only meta-score ranks like H:", bool(np.array_equal(np.argsort(a, kind="stable"), np.argsort(f[H_][0], kind="stable")) or np.corrcoef(a, f[H_][0])[0, 1] > 0.999999))


if __name__ == "__main__":
    if ARGS[0] == "selftest":
        selftest(ARGS[1])
    else:
        for sd in (int(x) for x in ARGS[1].split(",")):
            run(ARGS[0], sd, int(os.environ.get("JOBS", "3")))
