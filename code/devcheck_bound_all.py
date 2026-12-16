import os
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "devcheck_info.py")).read()
exec(_src[:_src.index("def null_sets(")])
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

DETF = os.path.join(m3.CK, "features_DET.npy") if cohort == "twente" else os.path.join(ORIG_OUT, cohort, "checkpoints", "features_DET.npy")
DET = np.nan_to_num(np.asarray(np.load(DETF, mmap_mode="r")[PT], np.float64))
blocks = {"A": F4[PT], "DET": DET}
for i in range(5):
    blocks[f"DET#{i}"] = shuffle_within(DET, 100 + i)
sets = {"A": ["A"], "A + DET": ["A", "DET"]}
res = run_bound("bound, 1-4 s pairs", blocks, sets, {"dD DET": lambda d: d["A + DET"] - d["A"]})
auc = {}
for nm, X in (("A", blocks["A"]), ("A + DET", np.hstack([blocks["A"], DET]))):
    sc = np.zeros(len(PT))
    for tr, te in GroupKFold(min(5, len(np.unique(PAT)))).split(X, LAB, PAT):
        sc[te] = RandomForestClassifier(300, min_samples_leaf=5, n_jobs=3, random_state=SEED).fit(X[tr], LAB[tr]).predict_proba(X[te])[:, 1]
    auc[nm] = roc_auc_score(LAB, sc)
log("pair AUC " + "; ".join(f"{k} {v:.3f}" for k, v in auc.items()))
out = pd.concat([res, pd.DataFrame([{"cohort": cohort, "analysis": "pair AUC (GroupKFold-5 RF)", "quantity": k, "estimate": v} for k, v in auc.items()])])
out.to_csv(os.path.join(OUTD, f"{cohort}__bound_all.csv"), index=False); log("saved")
