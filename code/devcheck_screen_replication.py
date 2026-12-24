import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, ROOT)
cohort = sys.argv[1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import precheck6_bayes_bound as b
import mx4_reeval as m4
from sklearn.decomposition import PCA

OUTR = dr.OUTR
meta, sig, _ = m4.build(cohort)
meta = meta.reset_index(drop=True)
if "run" not in meta:
    meta["run"] = 1
F4 = m4.features(cohort, meta, sig, "F4")
X = np.nan_to_num(np.asarray(F4[:, :F4.shape[1] // 3], float))
Z = PCA(10, random_state=0).fit_transform(b.rank_normal(X))
rng = np.random.default_rng(2026)
sets = {k: b.pairs(meta, v, rng) for k, v in b.LEADS.items()}
sets["FoG (positive control)"] = b.fog_pairs(meta, rng)
rows = []
for lab, (pos, neg) in sets.items():
    if len(pos) < 30:
        print(cohort, lab, "only", len(pos), "pairs", flush=True); continue
    r = b.analyse(m4.COHORTS[cohort]["label"], "", Z, meta, pos, neg, rng, 200, 200, True)
    r["window_set"] = lab; r["features"] = X.shape[1]
    r["lower limit above null 95th"] = r["D_sub_low"] > r["null_D_95th"]
    rows.append(r)
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUTR, f"screen_{cohort}.csv"), index=False)
print(S.T.to_string(), flush=True)

sys.argv = [sys.argv[0], cohort]
src = open(os.path.join(ROOT, "devcheck_info.py")).read()
exec(src[:src.index("def null_sets(")])
d = run_bound("bound, 1-4 s pairs", {"A": F4[PT]}, {"A": ["A"]}, {})
from sklearn.ensemble import RandomForestClassifier
sc = np.full(len(PT), np.nan)
for h in (0, 1):
    te, tr = HALF == h, HALF != h
    sc[te] = RandomForestClassifier(300, min_samples_leaf=5, n_jobs=2, random_state=42).fit(F4[PT][tr], LAB[tr]).predict_proba(F4[PT][te])[:, 1]
auc = np.mean([roc_auc_score(LAB[HALF == h], sc[HALF == h]) for h in (0, 1)])
d["pair AUC, two halves"] = auc
d.to_csv(os.path.join(OUTR, f"dhp_matched_{cohort}.csv"), index=False)
print(d.to_string())
