import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
PRE_W, POST_W = 8, 6
CACHES = [
    ("DAPHNET", "shank", "results_causal/cache_Shank.pkl"),
    ("DAPHNET", "thigh", "results_causal/cache_Thigh.pkl"),
    ("DAPHNET", "lower back", "results_causal/cache_Trunk.pkl"),
    ("Multimodal FoG", "shank", "results_li_causal/cache_Shank.pkl"),
    ("Multimodal FoG", "lower back", "results_li_causal/cache_Trunk.pkl"),
    ("FoG-STAR", "ankle", "results_fogstar_causal/cache_Shank.pkl"),
    ("FoG-STAR", "lower back", "results_fogstar_causal/cache_Trunk.pkl"),
    ("tdcsfog (lab)", "lower back", "results_mx2_external/cache_tdcsfog/cache_Trunk.pkl"),
    ("defog (home)", "lower back", "results_mx2_external/cache_defog/cache_Trunk.pkl"),
]
LEADS = {"lead 0.5 s": [1], "lead 1-2 s": [2, 3, 4], "lead 2.5-4 s": [5, 6, 7, 8]}
MAX_PER_CLASS = 1200


def rank_normal(X):
    Z = np.empty_like(X, dtype=float)
    n = len(X)
    for j in range(X.shape[1]):
        Z[:, j] = norm.ppf((rankdata(X[:, j]) - 0.5) / n)
    return Z


def structure(meta):
    y = meta["y2"].to_numpy() == 2
    key = meta["subject"].astype(str) + "_" + meta["run"].astype(str) + "_" + meta["seg"].astype(str)
    sid = pd.factorize(key)[0]
    n = len(meta)
    first = np.r_[True, sid[1:] != sid[:-1]]
    starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], n]
    zone = np.zeros(n, bool)
    post = np.zeros(n, bool)
    eps = []
    for a, b in zip(starts, ends):
        f = y[a:b]
        if not f.any():
            continue
        e = np.flatnonzero(np.diff(np.r_[0, f.astype(np.int8), 0]))
        for s, t in zip(e[::2] + a, e[1::2] + a):
            zone[max(a, s - PRE_W):min(b, t + POST_W)] = True
            post[t:min(b, t + POST_W)] = True
            eps.append((s, t, a))
    control = ~zone & ~y
    return y, sid, np.array(eps, int).reshape(-1, 3), control, post


def pairs(meta, leads, rng, min_pos=0, one_per_episode=False):
    y, sid, eps, control, post = structure(meta)
    okpos = meta["pos"].to_numpy() >= min_pos
    control = control & okpos
    ctrl_by_seg = pd.Series(np.flatnonzero(control)).groupby(sid[control]).apply(np.array).to_dict()
    pos, neg = [], []
    for s, t, a in eps:
        cand = [s - l for l in leads if s - l >= a and not y[s - l] and not post[s - l] and okpos[s - l]]
        if one_per_episode and cand:
            cand = [cand[rng.integers(0, len(cand))]]
        for w in cand:
            c = ctrl_by_seg.get(sid[w])
            if c is None or len(c) == 0:
                continue
            c = c[np.abs(c - w) >= PRE_W] if one_per_episode else c
            if len(c) == 0:
                continue
            pos.append(w)
            neg.append(c[rng.integers(0, len(c))])
    return np.array(pos, int), np.array(neg, int)


def fog_pairs(meta, rng, min_pos=0, one_per_episode=False):
    y, sid, eps, control, post = structure(meta)
    okpos = meta["pos"].to_numpy() >= min_pos
    control = control & okpos
    ctrl_by_seg = pd.Series(np.flatnonzero(control)).groupby(sid[control]).apply(np.array).to_dict()
    pos, neg = [], []
    cand_all = np.flatnonzero(y & okpos)
    if one_per_episode:
        ep_id = np.searchsorted(eps[:, 0], cand_all, side="right") - 1
        pick = pd.Series(cand_all).groupby(ep_id).apply(lambda v: v.iloc[rng.integers(0, len(v))]).to_numpy()
        cand_all = pick
    for w in cand_all:
        c = ctrl_by_seg.get(sid[w])
        if c is not None and len(c):
            pos.append(w)
            neg.append(c[rng.integers(0, len(c))])
    return np.array(pos, int), np.array(neg, int)


def fr_divergence(A, B):
    m, n = len(A), len(B)
    Z = np.vstack([A, B])
    lab = np.r_[np.zeros(m, bool), np.ones(n, bool)]
    D = squareform(pdist(Z))
    T = minimum_spanning_tree(D).tocoo()
    R = int(np.sum(lab[T.row] != lab[T.col]))
    return max(0.0, 1.0 - R * (m + n) / (2.0 * m * n))


def bounds(D):
    return 0.5 + 0.5 * D, 0.5 + 0.5 * np.sqrt(D)


def loso_bacc(Z, lab, groups, model):
    pred = np.zeros(len(lab))
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if len(np.unique(lab[tr])) < 2:
            continue
        clf = (LogisticRegression(max_iter=2000, C=0.5) if model == "logistic"
               else RandomForestClassifier(200, min_samples_leaf=5, n_jobs=-1, random_state=0))
        pred[te] = clf.fit(Z[tr], lab[tr]).predict_proba(Z[te])[:, 1]
    p = pred >= 0.5
    sens = p[lab == 1].mean()
    spec = (~p[lab == 0]).mean()
    return 0.5 * (sens + spec)


def analyse(name, sensor, Zall, meta, pos, neg, rng, n_boot, n_perm, do_clf):
    subj = meta["subject"].to_numpy()
    if len(pos) > MAX_PER_CLASS:
        k = rng.choice(len(pos), MAX_PER_CLASS, replace=False)
        pos, neg = pos[k], neg[k]
    A, B = Zall[pos], Zall[neg]
    D = fr_divergence(A, B)
    pats = np.unique(subj[pos])
    boot = []
    for _ in range(n_boot):
        ps = rng.choice(pats, max(2, int(round(0.8 * len(pats)))), replace=False)
        idx = np.concatenate([np.flatnonzero(subj[pos] == p) for p in ps])
        boot.append(fr_divergence(A[idx], B[idx]))
    null = []
    for _ in range(n_perm):
        sw = rng.random(len(pos)) < 0.5
        A2 = np.where(sw[:, None], B, A)
        B2 = np.where(sw[:, None], A, B)
        null.append(fr_divergence(A2, B2))
    lo_acc, hi_acc = bounds(D)
    row = {"cohort": name, "sensor": sensor, "pairs": len(pos), "patients": len(pats),
           "D": round(D, 4), "D_sub_low": round(float(np.percentile(boot, 2.5)), 4),
           "D_sub_high": round(float(np.percentile(boot, 97.5)), 4),
           "null_D_mean": round(float(np.mean(null)), 4), "null_D_95th": round(float(np.percentile(null, 95)), 4),
           "p_perm": (1 + int(np.sum(np.array(null) >= D))) / (1 + n_perm),
           "best_bacc_lower": round(lo_acc, 3), "best_bacc_upper": round(hi_acc, 3)}
    if do_clf:
        Z = np.vstack([A, B])
        lab = np.r_[np.ones(len(A), int), np.zeros(len(B), int)]
        g = np.r_[subj[pos], subj[neg]]
        row["loso_bacc_logistic"] = round(loso_bacc(Z, lab, g, "logistic"), 3)
        row["loso_bacc_rf"] = round(loso_bacc(Z, lab, g, "rf"), 3)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--pca", default="10")
    args = ap.parse_args()
    n_boot, n_perm = (20, 20) if args.quick else (200, 200)
    out = os.path.join(ROOT, "results_precheck_chance")
    os.makedirs(out, exist_ok=True)
    rows = []
    t0 = time.time()
    for name, sensor, rel in CACHES:
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            print(f"[skip] {name} {sensor}")
            continue
        _, X, meta, _ = pickle.load(open(path, "rb"))
        meta = meta.reset_index(drop=True)
        Z = rank_normal(X.to_numpy(float))
        for d in [int(x) for x in args.pca.split(",")]:
            Zd = PCA(d, random_state=0).fit_transform(Z) if d < Z.shape[1] else Z
            rng = np.random.default_rng(2026)
            sets = dict((k, pairs(meta, v, rng)) for k, v in LEADS.items())
            sets["FoG (positive control)"] = fog_pairs(meta, rng)
            for lab, (pos, neg) in sets.items():
                if len(pos) < 30:
                    continue
                r = analyse(name, sensor, Zd, meta, pos, neg, rng, n_boot, n_perm, do_clf=True)
                r.update({"window_set": lab, "pca_dims": d})
                rows.append(r)
                print({k: r[k] for k in ["cohort", "sensor", "window_set", "pca_dims", "pairs", "D", "D_sub_low",
                                         "D_sub_high", "null_D_95th", "best_bacc_lower", "best_bacc_upper",
                                         "loso_bacc_logistic", "loso_bacc_rf"]}, flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(out, "B1_bounds.csv"), index=False)
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
