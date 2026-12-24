import os, sys
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "devcheck_info.py")).read()
exec(_src[:_src.index("def null_sets(")])
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import devcheck_minirocket_core as MR

cols = [0, 1, 2, 3, 4, 5] if cohort == "twente" else [c for g in m4.COHORTS[cohort]["groups"] for c in g]
DETF = os.path.join(m3.CK, "features_DET.npy") if cohort == "twente" else os.path.join(ORIG_OUT, cohort, "checkpoints", "features_DET.npy")
DET = np.nan_to_num(np.asarray(np.load(DETF, mmap_mode="r")[PT], np.float64))
A = np.asarray(F4[PT], np.float64)
X4 = []
for w in PT:
    e = (meta.pos.to_numpy()[w] + 1) * Wn; x = sig[(subj[w], meta.seg.to_numpy()[w])][:, cols]
    a = x[max(0, e - 4 * fs):e].astype(np.float64)
    if len(a) < 4 * fs:
        a = np.vstack([np.zeros((4 * fs - len(a), len(cols))), a])
    X4.append(a.T)
X4 = np.array(X4, np.float32); y = LAB.astype(int)
sc = {k: np.zeros(len(y)) for k in ("RF A", "RF A + DET", "MiniRocket + ridge")}
for h in (0, 1):
    te, tr = HALF == h, HALF != h
    rf = lambda Z: RandomForestClassifier(300, min_samples_leaf=5, n_jobs=3, random_state=42).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    sc["RF A"][te] = rf(A); sc["RF A + DET"][te] = rf(np.hstack([A, DET]))
    mr = MR.MiniRocket(X4.shape[2], X4.shape[1]).fit(X4[tr], np.random.default_rng(42 + h))
    Ftr, Fte = mr.transform(X4[tr]).astype(np.float32), mr.transform(X4[te]).astype(np.float32)
    sc["MiniRocket + ridge"][te] = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))).fit(Ftr, y[tr]).decision_function(Fte)
auc = {k: roc_auc_score(y, v) for k, v in sc.items()}
rng = np.random.default_rng(7); pats = np.unique(PAT); idx = {p: np.flatnonzero(PAT == p) for p in pats}
B = {k: [] for k in list(sc) + ["MiniRocket - RF A"]}
for _ in range(1000):
    ii = np.concatenate([idx[p] for p in rng.choice(pats, len(pats))])
    if y[ii].min() == y[ii].max():
        continue
    b = {k: roc_auc_score(y[ii], v[ii]) for k, v in sc.items()}
    for k in sc:
        B[k].append(b[k])
    B["MiniRocket - RF A"].append(b["MiniRocket + ridge"] - b["RF A"])
rows = [{"cohort": cohort, "quantity": f"pair AUC, {k}", "estimate": auc[k], "lo": np.quantile(B[k], 0.025), "hi": np.quantile(B[k], 0.975)} for k in sc]
rows.append({"cohort": cohort, "quantity": "MiniRocket - RF A", "estimate": auc["MiniRocket + ridge"] - auc["RF A"], "lo": np.quantile(B["MiniRocket - RF A"], 0.025), "hi": np.quantile(B["MiniRocket - RF A"], 0.975)})
rows.append({"cohort": cohort, "quantity": "pairs", "estimate": int(y.sum()), "lo": len(pats), "hi": X4.shape[1]})
pd.DataFrame(rows).to_csv(os.path.join(OUTD, f"{cohort}__pair_auc_halves.csv"), index=False)
log("pair AUC halves " + "; ".join(f"{k} {v:.3f}" for k, v in auc.items()))
