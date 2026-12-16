import os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import mx4_reeval as m4
_c = sys.argv[1]
if _c != "twente" and not os.path.exists(os.path.join(m4.OUT, _c, "checkpoints", "features_F4.npy")):
    m4.OUT = os.path.join(ROOT, "results_devcheck", "mx4_cache")
_src = open(os.path.join(ROOT, "devcheck_target.py")).read()
exec(_src[:_src.index("def fold_match(")])
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
NPZ = lambda tag: os.path.join(OUTD, f"{cohort}__{tag}.npz")
zA = np.load(NPZ("RF_as_A__A_target__k1__A_features")); zH = np.load(NPZ("HGB__A_target__A_features"))
pp, nn = PAIRS["1-4 s"]; m = len(pp)
assert len(zA["sc"]) == n and np.array_equal(P[pp], zA["pat_1-4 s"])
assert np.array_equal(zA["sc"][pp], zA["pos_1-4 s"].astype(np.float32)) and np.array_equal(zA["sc"][nn], zA["neg_1-4 s"].astype(np.float32))
assert np.array_equal(elig, zA["elig"]) and np.array_equal(zone_ok, zA["zone_ok"])
log("pairs, eligibility and zones identical to the stored A run")
folds = list(GroupKFold(5).split(np.arange(NP), groups=np.arange(NP)))


def a_rows(tr_pat, rng):
    trm = np.isin(P, tr_pat)
    pos = np.flatnonzero(posok & trm); neg = np.flatnonzero(negok & trm)
    if cohort == "twente" and len(neg) > m3.NOFOG_RATIO * len(pos):
        neg = np.sort(rng.choice(neg, m3.NOFOG_RATIO * len(pos), replace=False))
    rows = np.r_[pos, neg]; yy = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    w = np.where(yy == 1, len(yy) / (2 * len(pos)), len(yy) / (2 * len(neg)))
    return rows, yy, w


def hgb(X, rows, yy, w, pred):
    return HistGradientBoostingClassifier(random_state=SEED).fit(X[rows], yy, sample_weight=w).predict_proba(X[pred])[:, 1]


tr0, te0 = folds[0]
rows, yy, w = a_rows(tr0, np.random.default_rng(SEED)); pred0 = np.flatnonzero(np.isin(P, te0) & elig)
t1 = time.time(); rep = hgb(F4, rows, yy, w, pred0)
log(f"reproduction of stored HGB on A features, fold 0: max abs diff {np.max(np.abs(rep - zH['sc'][pred0])):.2e}, corr {np.corrcoef(rep, zH['sc'][pred0])[0, 1]:.6f}, {time.time() - t1:.0f} s for one fit on {len(rows)} rows")
XD = np.hstack([F4, DET]); tag = "HGB__A_target__A_+_deterioration"
sc = np.full(n, np.nan)
for k, (tr_i, te_i) in enumerate(folds):
    rows, yy, w = a_rows(tr_i, np.random.default_rng(SEED))
    pred = np.flatnonzero(np.isin(P, te_i) & elig)
    sc[pred] = hgb(XD, rows, yy, w, pred)
    log(f"fold {k} done")
np.savez(NPZ(tag), **{f"pos_{k2}": sc[v[0]] for k2, v in PAIRS.items()}, **{f"neg_{k2}": sc[v[1]] for k2, v in PAIRS.items()},
         **{f"pat_{k2}": P[v[0]] for k2, v in PAIRS.items()}, sc=sc.astype(np.float32), P=P.astype(np.int16), zone_ok=zone_ok, elig=elig,
         un=zA["un"], t2=zA["t2"], fp_all=zA["fp_all"], fp_un=zA["fp_un"])
yv = np.r_[np.ones(m), np.zeros(m)]
log("done", tag, "AUC 1-4 s", round(roc_auc_score(yv, np.r_[sc[pp], sc[nn]]), 3), "| HGB on A features", round(roc_auc_score(yv, np.r_[zH["pos_1-4 s"], zH["neg_1-4 s"]]), 3),
    "| RF A", round(roc_auc_score(yv, np.r_[zA["pos_1-4 s"], zA["neg_1-4 s"]]), 3))
