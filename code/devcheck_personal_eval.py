import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
D = os.path.join(ROOT, "results_devcheck")
OUTR = os.path.join(D, "robustness"); os.makedirs(OUTR, exist_ok=True)
NB = 2000


def auc(z, lead, sel=None):
    sp, sn = z[f"pos_{lead}"], z[f"neg_{lead}"]
    if sel is not None:
        sp, sn = sp[sel], sn[sel]
    return roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(sn))], np.r_[sp, sn])


def fp_exact(z):
    sc, P, el, zo, un, t2 = z["sc"], z["P"], z["elig"], z["zone_ok"], z["un"], float(z["t2"][0])
    ok = el & ~np.isnan(sc); th = np.quantile(sc[ok], 1 - t2)
    above, tie = ok & (sc > th), ok & (sc == th)
    w = above + (t2 * ok.sum() - above.sum()) / max(tie.sum(), 1) * tie
    NP = int(P.max()) + 1; out = np.zeros((NP, 4))
    for p in range(NP):
        a = zo & (P == p) & ok; u = a & un
        out[p] = [w[a].sum(), a.sum(), w[u].sum(), u.sum()]
    return out


def rate(c, i, j, idx):
    return 100 * c[idx, i].sum() / max(c[idx, j].sum(), 1)


rows = []
for c in ("twente", "tdcsfog"):
    A, C = (np.load(os.path.join(D, f"{c}__personal__{k}.npz")) for k in ("A", "personal"))
    pa = A["pat_1-4 s"]; pats = np.unique(pa); rng = np.random.default_rng(2026)
    assert np.array_equal(pa, C["pat_1-4 s"])
    fA, fC = fp_exact(A), fp_exact(C)
    d_auc, d_fp = [], []
    for _ in range(NB):
        b = rng.choice(pats, len(pats)); sel = np.concatenate([np.flatnonzero(pa == q) for q in b])
        d_auc.append(auc(C, "1-4 s", sel) - auc(A, "1-4 s", sel))
        d_fp.append([rate(fC, 0, 1, b) - rate(fA, 0, 1, b), rate(fC, 2, 3, b) - rate(fA, 2, 3, b)])
    d_fp = np.array(d_fp); allp = np.arange(fA.shape[0]); lo, hi = np.percentile(d_auc, [2.5, 97.5])
    rows.append({"cohort": c, "measure": "dAUC 1-4 s", "A": auc(A, "1-4 s"), "personal": auc(C, "1-4 s"), "estimate": auc(C, "1-4 s") - auc(A, "1-4 s"), "lo": lo, "hi": hi,
                 "MDE (80% power)": 2.8 * (hi - lo) / 3.92,
                 "dFP all, equal pooled cue-on": f"{rate(fC, 0, 1, allp) - rate(fA, 0, 1, allp):+.2f} [{np.percentile(d_fp[:, 0], 2.5):+.2f}, {np.percentile(d_fp[:, 0], 97.5):+.2f}]",
                 "dFP unmatched": f"{rate(fC, 2, 3, allp) - rate(fA, 2, 3, allp):+.2f} [{np.percentile(d_fp[:, 1], 2.5):+.2f}, {np.percentile(d_fp[:, 1], 97.5):+.2f}]",
                 "participants": len(pats), "pairs": len(pa)})
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTR, "personal_calibration.csv"), index=False)
pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))
