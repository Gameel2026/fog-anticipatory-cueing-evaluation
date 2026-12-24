import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, ROOT)
COHORTS = sys.argv[1].split(","); sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
import precheck6_bayes_bound as b
import mx4_reeval as m4
from sklearn.decomposition import PCA

N = 200
for c in COHORTS:
    meta, sig, _ = m4.build(c); meta = meta.reset_index(drop=True); del sig
    if "run" not in meta:
        meta["run"] = 1
    F4 = np.load(os.path.join(m4.OUT, c, "checkpoints", "features_F4.npy"), mmap_mode="r")
    Z = PCA(10, random_state=0).fit_transform(b.rank_normal(np.nan_to_num(np.asarray(F4[:, :72], float))))
    rng = np.random.default_rng(2026)
    pos, neg = {k: b.pairs(meta, v, rng) for k, v in b.LEADS.items()}["lead 1-2 s"]
    allp = len(pos)
    if len(pos) > b.MAX_PER_CLASS:
        k = rng.choice(len(pos), b.MAX_PER_CLASS, replace=False); pos, neg = pos[k], neg[k]
    A, B = Z[pos], Z[neg]; subj = meta["subject"].to_numpy()[pos]; pats = np.unique(subj)
    D = b.fr_divergence(A, B)
    ix = {p: np.flatnonzero(subj == p) for p in pats}
    sub, boot, null = [], [], []
    for _ in range(N):
        i = np.concatenate([ix[p] for p in rng.choice(pats, max(2, int(round(0.8 * len(pats)))), replace=False)]); sub.append(b.fr_divergence(A[i], B[i]))
        i = np.concatenate([ix[p] for p in rng.choice(pats, len(pats), replace=True)]); boot.append(b.fr_divergence(A[i], B[i]))
        sw = rng.random(len(pos)) < 0.5; null.append(b.fr_divergence(np.where(sw[:, None], B, A), np.where(sw[:, None], A, B)))
    q = lambda v, p: float(np.percentile(v, p)); n95 = q(null, 95)
    r = {"cohort": c, "participants": len(pats), "pairs": len(pos), "pairs before cap": allp, "D": D, "subsample_lo": q(sub, 2.5), "subsample_hi": q(sub, 97.5),
         "bootstrap_lo": q(boot, 2.5), "bootstrap_hi": q(boot, 97.5), "null95": n95, "rule subsample": q(sub, 2.5) > n95, "rule bootstrap": q(boot, 2.5) > n95}
    pd.DataFrame([r]).to_csv(os.path.join(dr.OUTR, f"screen_uniform_{c}.csv"), index=False); print(r, flush=True)
