import os, sys, pickle, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import mx3_twente as m3, mx4_reeval as m4
OUTD = os.path.join(ROOT, "results_devcheck"); os.makedirs(OUTD, exist_ok=True)
cohort = sys.argv[1]; SEED = 42; H = 16
LEADS = {"0.5 s": [1], "1-2 s": [2, 3, 4], "2.5-4 s": [5, 6, 7, 8]}
t0 = time.time()
log = lambda *a: print(f"[{cohort} {time.time() - t0:6.0f}s]", *a, flush=True)
if cohort == "twente":
    meta, sig, _, _ = m3.build_cohort()
    F4 = np.load(os.path.join(m3.CK, "features_AG4.npy"), mmap_mode="r")
    fs, groups = m3.FS, [[0, 1, 2], [3, 4, 5]]
else:
    cp = [os.path.join(m4.OUT, cohort, "checkpoints", "cohort.pkl")] + [os.path.join(ROOT, d, "results_mx4", cohort, "checkpoints", "cohort.pkl") for d in ("to_laptopA_2", "to_laptopA")]
    meta, sig, _ = pickle.load(open([p for p in cp if os.path.exists(p)][0], "rb"))
    F4 = m4.features(cohort, meta, sig, "F4")
    fs, groups = m4.COHORTS[cohort]["fs"], m4.COHORTS[cohort]["groups"]
meta = meta.reset_index(drop=True); n = len(meta); Wn = fs // 2
F4 = np.asarray(F4, np.float32)
y2 = meta["y2"].to_numpy(); y4 = m3.relabel(meta, y2)
ev = m3.Ev(meta, y2, np.arange(n))
subj = meta.subject.to_numpy(); P = pd.factorize(subj)[0]; NP = P.max() + 1
seg_pos = np.arange(n) - ev.seg_start
elig = seg_pos >= H - 1
nf = F4.shape[1] // 3; Fw = F4[:, :nf].astype(np.float64)
cols = lambda gi, j: [(sum(len(g) for g in groups[:gi]) + a) * 24 + j for a in range(len(groups[gi]))]


def roll_mean(v, k):
    cs = np.r_[0.0, np.cumsum(v)]; i = np.arange(n); a = np.maximum(i - k + 1, ev.seg_start)
    return (cs[i + 1] - cs[a]) / (i + 1 - a)


QJ = {"rms": 13, "std": 7, "loco": 14, "frz": 15, "ratio": 16, "meanf": 18, "peakf": 23}
LOGQ = {"rms", "std", "loco", "frz", "ratio"}
hist = np.clip(np.arange(n)[:, None] - np.arange(H)[::-1][None, :], 0, n - 1)
x8 = np.arange(8) - 3.5; x16 = np.arange(16) - 7.5
D = []
for gi, g in enumerate(groups):
    for q, j in QJ.items():
        v = Fw[:, cols(gi, j)].mean(1); v = np.log(np.abs(v) + 1e-8) if q in LOGQ else v
        Hv = v[hist]
        D += [(Hv[:, -8:] * x8).sum(1) / (x8 ** 2).sum(), (Hv * x16).sum(1) / (x16 ** 2).sum(), Hv[:, -4:].mean(1) - Hv[:, :12].mean(1), Hv.std(1)]
    del Hv
    L = 4 * fs; lags = np.arange(int(0.3 * fs), int(1.5 * fs))
    reg = np.full((n, 2), np.nan); stp = np.full((n, 2), np.nan)
    for (s, sg), idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
        x = np.linalg.norm(sig[(s, sg)][:, g].astype(np.float32), axis=1)
        ends = (meta.pos.to_numpy()[idx] + 1) * Wn
        for b, off in enumerate((0, L)):
            e = ends - off; ok = e - L >= 0
            if not ok.any():
                continue
            ii = idx[ok]; ee = e[ok]
            for c in range(0, len(ee), 4000):
                M = np.stack([x[k - L:k] for k in ee[c:c + 4000]]).astype(np.float64)
                M -= M.mean(1, keepdims=True)
                f = np.fft.rfft(M, 2 * L, axis=1); ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :L]
                ac = ac[:, lags] / (ac[:, :1] + 1e-12)
                reg[ii[c:c + 4000], b] = ac.max(1); stp[ii[c:c + 4000], b] = lags[ac.argmax(1)] / fs
    D += [reg[:, 0], stp[:, 0], reg[:, 0] - reg[:, 1], stp[:, 0] - stp[:, 1]]
DET = np.nan_to_num(np.column_stack(D)).astype(np.float32); del D, hist
log("features", F4.shape, DET.shape)
XS = {"A features": F4, "A + deterioration": np.hstack([F4, DET])}
try:
    import psutil; psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass
from sklearn.neighbors import NearestNeighbors
tb = np.digitize(seg_pos, [30, 60, 120, 240])
el = meta["element"].astype(str).to_numpy() if "element" in meta else np.full(n, "-")
lkey = pd.Series(list(zip(P, meta["act_ref"].to_numpy(), el, tb))).factorize()[0]
negok = (y4 == 0) & elig
posok = (y4 == 1) & elig
zone_ok = ~ev.zone & ~ev.fog & elig
gm = np.column_stack([roll_mean(Fw[:, c], 4) for c in cols(0, 0)])
gm = gm / (np.linalg.norm(gm, axis=1, keepdims=True) + 1e-12)
desc = [np.log(roll_mean(Fw[:, cols(0, 7)].mean(1), 4) + 1e-8), gm[:, 0], gm[:, 1], gm[:, 2],
        np.log(roll_mean(Fw[:, cols(0, 14)].mean(1), 4) + 1e-8), np.log1p(seg_pos * 0.5)]
if len(groups) > 1:
    desc.append(np.log(roll_mean(Fw[:, cols(1, 13)].mean(1), 4) + 1e-8))
DESC = np.column_stack(desc)
rng0 = np.random.default_rng(7)
lpool = pd.Series(np.flatnonzero(negok)).groupby(lkey[negok]).apply(np.array).to_dict()
PAIRS = {}
for lab, leads in (("1-4 s", list(range(2, 9))), ("0.5 s", [1])):
    pp, nn = [], []
    for s in ev.es:
        cand = [s - l for l in leads if s - l >= ev.seg_start[s] + H - 1 and y4[s - l] == 1]
        if not cand:
            continue
        w = cand[rng0.integers(0, len(cand))]
        c = lpool.get(lkey[w])
        if c is None:
            continue
        pp.append(w); nn.append(c[rng0.integers(0, len(c))])
    PAIRS[lab] = (np.array(pp, int), np.array(nn, int))
log("label-matched evaluation pairs", {k: len(v[0]) for k, v in PAIRS.items()})


def fold_match(tr_pat, k):
    trm = np.isin(P, tr_pat) & elig
    mu, sd = DESC[trm].mean(0), DESC[trm].std(0) + 1e-9
    Z = (DESC - mu) / sd
    hard, dists = [], []
    rng = np.random.default_rng(11)
    for p in tr_pat:
        neg = np.flatnonzero(negok & (P == p)); pos = np.flatnonzero(posok & (P == p))
        if len(neg) == 0 or len(pos) == 0:
            continue
        d, i = NearestNeighbors(n_neighbors=min(k, len(neg))).fit(Z[neg]).kneighbors(Z[pos])
        hard.append(neg[i[np.arange(len(pos)), rng.integers(0, i.shape[1], len(pos))]]); dists.append(d[:, 0])
    tpos = np.flatnonzero(posok & np.isin(P, tr_pat))
    return Z, np.concatenate(hard), np.quantile(np.concatenate(dists), 0.95), NearestNeighbors(n_neighbors=1).fit(Z[tpos])


def train_set(tr_pat, target, rng, hard):
    trm = np.isin(P, tr_pat)
    pos = np.flatnonzero(posok & trm); alln = np.flatnonzero(negok & trm)
    if cohort == "twente" and len(alln) > m3.NOFOG_RATIO * len(pos):
        alln = np.sort(rng.choice(alln, m3.NOFOG_RATIO * len(pos), replace=False))
    hard = hard[np.isin(P[hard], tr_pat)]
    if target == "A target":
        negs = [alln]
    elif target == "label-matched":
        lp = pd.Series(np.flatnonzero(negok & trm)).groupby(lkey[negok & trm]).apply(np.array).to_dict()
        negs = [np.array([lp[lkey[w]][rng.integers(0, len(lp[lkey[w]]))] for w in pos if lkey[w] in lp], int)]
    elif target.startswith("sensor-matched"):
        negs = [hard]
    else:
        negs = [alln, hard]
    rows = np.r_[pos, np.concatenate(negs)]
    yy = np.r_[np.ones(len(pos)), np.zeros(sum(len(x) for x in negs))].astype(int)
    w = np.r_[np.full(len(pos), 0.5 / len(pos)), np.concatenate([np.full(len(x), 0.5 / len(negs) / max(len(x), 1)) for x in negs])]
    return rows, yy, w * len(rows)


def fit_score(X, rows, yy, w, pred, learner):
    Xtr = X[rows]
    if learner == "RF as A":
        feats = m4.mi_rank(Xtr, yy, SEED)[:m4.K_FEATS]
        rf = RandomForestClassifier(n_estimators=m4.N_TREES, n_jobs=-1, random_state=SEED).fit(Xtr[:, feats], yy, sample_weight=w)
        return rf.predict_proba(X[pred][:, feats])[:, 1]
    sc = StandardScaler().fit(Xtr); kk = np.random.default_rng(SEED).choice(len(rows), min(50000, len(rows)), replace=False)
    pca = PCA(30, random_state=0).fit(np.nan_to_num(sc.transform(Xtr[kk])))
    Zf = lambda A_: np.clip(np.nan_to_num(pca.transform(np.nan_to_num(sc.transform(A_)))), -20, 20)
    return LogisticRegression(C=0.5, max_iter=2000).fit(Zf(Xtr), yy, sample_weight=w).predict_proba(Zf(X[pred]))[:, 1]


folds = list(GroupKFold(5).split(np.arange(NP), groups=np.arange(NP)))
FOLD = []
for k, (tr_i, te_i) in enumerate(folds):
    Z, hard1, d95, nn_pos = fold_match(tr_i, 1)
    _, hard3, _, _ = fold_match(tr_i, 3)
    te = np.isin(P, te_i) & zone_ok
    un = np.zeros(n, bool); idx = np.flatnonzero(te)
    un[idx] = nn_pos.kneighbors(Z[idx])[0][:, 0] > d95
    inner = []
    for a, bb in GroupKFold(3).split(np.array(sorted(tr_i)), groups=np.array(sorted(tr_i))):
        ta, tb_ = np.array(sorted(tr_i))[a], np.array(sorted(tr_i))[bb]
        _, ih1, _, _ = fold_match(ta, 1); _, ih3, _, _ = fold_match(ta, 3)
        inner.append((ta, tb_, ih1, ih3))
    a_ = meta.act_ref.to_numpy()
    FOLD.append({"tr": np.array(sorted(tr_i)), "te": te_i, "hard": {1: hard1, 3: hard3}, "un": un, "inner": inner})
    pos_tr = np.flatnonzero(posok & np.isin(P, tr_i))
    log(f"fold {k}: hard negatives {len(hard1)}, same activity as its positive {np.mean(a_[pos_tr[:len(hard1)]] == a_[hard1]) if len(hard1) == len(pos_tr) else np.nan:.3f}, "
        f"same element {np.mean(el[pos_tr] == el[hard1]) if len(hard1) == len(pos_tr) else np.nan:.3f}, unmatched share of test non-FoG {un[te].mean():.3f}")
UN = np.zeros(n, bool)
for F in FOLD:
    UN |= F["un"]
CONF = [("RF as A", "A target", fx, 1) for fx in XS] + [("RF as A", "mixed", fx, 1) for fx in XS] + \
       [("cheap", t, fx, kk) for fx in XS for t, kk in (("A target", 1), ("label-matched", 1), ("sensor-matched", 1), ("mixed", 1), ("mixed", 3))]
for learner, target, fx, kk in CONF:
    tag = f"{learner}|{target}|k{kk}|{fx}"
    path = os.path.join(OUTD, f"{cohort}__" + tag.replace(" ", "_").replace("|", "__") + ".npz")
    if os.path.exists(path) and "sc" in np.load(path).files:
        continue
    X = XS[fx]; lrn = "RF as A" if learner == "RF as A" else "cheap"
    sc = np.full(n, np.nan); th_p = np.full(NP, np.nan)
    for F in FOLD:
        rng = np.random.default_rng(SEED)
        oof = np.full(n, np.nan)
        for ta, tb_, ih1, ih3 in F["inner"]:
            r, yy, w = train_set(ta, target, rng, ih1 if kk == 1 else ih3)
            pr_ = np.flatnonzero(np.isin(P, tb_) & elig)
            oof[pr_] = fit_score(X, r, yy, w, pr_, lrn)
        trm = np.isin(P, F["tr"]) & elig
        th = np.quantile(oof[trm], 1 - ev.zone[trm].mean())
        r, yy, w = train_set(F["tr"], target, rng, F["hard"][kk])
        pred = np.flatnonzero(np.isin(P, F["te"]) & elig)
        sc[pred] = fit_score(X, r, yy, w, pred, lrn)
        th_p[F["te"]] = th
    fpa = np.zeros((NP, 2)); fpu = np.zeros((NP, 2)); con = np.zeros((NP, 2))
    for F in FOLD:
        for p in F["te"]:
            m_all = (P == p) & zone_ok; m_un = m_all & F["un"]; m_c = (P == p) & elig
            fpa[p] = [(sc[m_all] >= th_p[p]).sum(), m_all.sum()]; fpu[p] = [(sc[m_un] >= th_p[p]).sum(), m_un.sum()]
            con[p] = [(sc[m_c] >= th_p[p]).sum(), m_c.sum()]
    np.savez(path, **{f"pos_{k2}": sc[v[0]] for k2, v in PAIRS.items()}, **{f"neg_{k2}": sc[v[1]] for k2, v in PAIRS.items()},
             **{f"pat_{k2}": P[v[0]] for k2, v in PAIRS.items()}, fp_all=fpa, fp_un=fpu, cue=con,
             sc=sc.astype(np.float32), th_train=th_p, P=P.astype(np.int16), zone_ok=zone_ok, elig=elig, un=UN,
             t2=np.array([np.mean([ev.zone[np.isin(P, F["tr"]) & elig].mean() for F in FOLD])]))
    log("done", tag, "AUC 1-4 s", round(roc_auc_score(np.r_[np.ones(len(PAIRS['1-4 s'][0])), np.zeros(len(PAIRS['1-4 s'][0]))], np.r_[sc[PAIRS['1-4 s'][0]], sc[PAIRS['1-4 s'][1]]]), 3),
        "FP all %", round(100 * fpa[:, 0].sum() / fpa[:, 1].sum(), 2), "FP unmatched %", round(100 * fpu[:, 0].sum() / max(fpu[:, 1].sum(), 1), 2))
log("all configurations done")
