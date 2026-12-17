import os
import sys
import pickle
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kaggle_convert as kc
from fog_pipeline import Config, load_daphnet, segment_windows, extract_features

OUT = os.path.join(HERE, "results_precheck_chance")
NEW = os.path.join(OUT, "defog_back_rebuilt")
CACHE = os.path.join(HERE, "results_mx2_external", "cache_defog", "cache_Trunk.pkl")
PRE_W, POST_W = 8, 6
LEADS = {"lead 0.5 s": [1], "lead 1-2 s": [2, 3, 4], "lead 2.5-4 s": [5, 6, 7, 8]}
MAX_PER_CLASS = 1200
N_BOOT = N_PERM = 20
CFG = Config(causal_filter=True, sensors=("tr",), n_estimators=100)


def marks(e, n, k):
    m = np.zeros(n, bool)
    for a, b in zip(e.Init, e.Completion):
        m[int(round(a * k)):int(round(b * k))] = True
    return m


def convert(path, kind, fog):
    sp = kc.SPEC[kind]
    d = pd.read_csv(path)
    valid = d["Valid"].astype(bool).to_numpy() & d["Task"].astype(bool).to_numpy()
    acc = d[["AccAP", "AccV", "AccML"]].to_numpy(float) * sp["scale"]
    n_in = len(d)
    if n_in < 2 * sp["fs"]:
        return None
    rs = kc.resample_poly(acc, sp["up"], sp["down"], axis=0)
    src = np.minimum(np.round(np.arange(len(rs)) * sp["fs"] / kc.FS_OUT).astype(int), n_in - 1)
    lab = np.where(fog(d, n_in)[src], 2, 1)
    lab[~valid[src]] = 0
    return rs, kc.merge_gaps(lab)


def save(path, rs, lab):
    t = np.arange(len(lab)) * 1000.0 / kc.FS_OUT
    z = np.zeros((len(lab), 3))
    np.savetxt(path, np.column_stack([t, z, z, rs, lab]), fmt="%.6g")


def rebuild():
    os.makedirs(NEW, exist_ok=True)
    src = os.path.join(kc.OUT, "defog_back")
    ev = pd.read_csv(os.path.join(kc.ROOT, "events.csv"))
    mp = pd.read_csv(os.path.join(kc.OUT, "kaggle_subject_mapping.csv"))
    checked = 0
    for r in mp[mp.folder == "defog_back"].itertuples(index=False):
        out = os.path.join(NEW, r.S + ".txt")
        if r.kind != "notype":
            with open(os.path.join(src, r.S + ".txt"), "rb") as f, open(out, "wb") as g:
                g.write(f.read())
            continue
        path = os.path.join(kc.ROOT, "train", r.kind, r.Id + ".csv")
        if checked < 3:
            save(out, *convert(path, r.kind, lambda d, n: d["Event"].to_numpy() > 0))
            assert open(out, "rb").read() == open(os.path.join(src, r.S + ".txt"), "rb").read(), r.S
            checked += 1
        save(out, *convert(path, r.kind, lambda d, n: marks(ev[ev.Id == r.Id], n, 100)))
    print("released-label conversion reproduced for", checked, "files", flush=True)


def windows():
    w1, m1 = segment_windows(load_daphnet(NEW), CFG)
    m1 = m1.reset_index(drop=True)
    if os.path.exists(CACHE):
        _, X, m0, _ = pickle.load(open(CACHE, "rb"))
        m0 = m0.reset_index(drop=True)
        assert m0.drop(columns="y2").equals(m1.drop(columns="y2"))
        print("features from", CACHE, "| windows relabelled", int((m0.y2 != m1.y2).sum()), flush=True)
    else:
        X = extract_features(w1, CFG)
        print("features extracted from the converted files", flush=True)
    meta = m1[["subject", "run", "seg", "pos", "y2"]].copy()
    return X.reset_index(drop=True), meta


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
    starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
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
    return y, sid, np.array(eps, int).reshape(-1, 3), ~zone & ~y, post


def pairs(meta, leads, rng):
    y, sid, eps, control, post = structure(meta)
    okpos = meta["pos"].to_numpy() >= 0
    control = control & okpos
    ctrl_by_seg = pd.Series(np.flatnonzero(control)).groupby(sid[control]).apply(np.array).to_dict()
    pos, neg = [], []
    for s, t, a in eps:
        for w in [s - l for l in leads if s - l >= a and not y[s - l] and not post[s - l] and okpos[s - l]]:
            c = ctrl_by_seg.get(sid[w])
            if c is None or len(c) == 0:
                continue
            pos.append(w)
            neg.append(c[rng.integers(0, len(c))])
    return np.array(pos, int), np.array(neg, int)


def fog_pairs(meta, rng):
    y, sid, eps, control, post = structure(meta)
    okpos = meta["pos"].to_numpy() >= 0
    control = control & okpos
    ctrl_by_seg = pd.Series(np.flatnonzero(control)).groupby(sid[control]).apply(np.array).to_dict()
    pos, neg = [], []
    for w in np.flatnonzero(y & okpos):
        c = ctrl_by_seg.get(sid[w])
        if c is not None and len(c):
            pos.append(w)
            neg.append(c[rng.integers(0, len(c))])
    return np.array(pos, int), np.array(neg, int)


def fr_divergence(A, B):
    m, n = len(A), len(B)
    lab = np.r_[np.zeros(m, bool), np.ones(n, bool)]
    T = minimum_spanning_tree(squareform(pdist(np.vstack([A, B])))).tocoo()
    R = int(np.sum(lab[T.row] != lab[T.col]))
    return max(0.0, 1.0 - R * (m + n) / (2.0 * m * n))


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
    return 0.5 * (p[lab == 1].mean() + (~p[lab == 0]).mean())


def analyse(Zall, meta, pos, neg, rng, boot_mode):
    subj = meta["subject"].to_numpy()
    if len(pos) > MAX_PER_CLASS:
        k = rng.choice(len(pos), MAX_PER_CLASS, replace=False)
        pos, neg = pos[k], neg[k]
    A, B = Zall[pos], Zall[neg]
    D = fr_divergence(A, B)
    pats = np.unique(subj[pos])
    boot = []
    for _ in range(N_BOOT):
        if boot_mode == "patientboot":
            ps = rng.choice(pats, len(pats), replace=True)
        else:
            ps = rng.choice(pats, max(2, int(round(0.8 * len(pats)))), replace=False)
        idx = np.concatenate([np.flatnonzero(subj[pos] == p) for p in ps])
        boot.append(fr_divergence(A[idx], B[idx]))
    null = []
    for _ in range(N_PERM):
        sw = rng.random(len(pos)) < 0.5
        null.append(fr_divergence(np.where(sw[:, None], B, A), np.where(sw[:, None], A, B)))
    row = {"pairs": len(pos), "patients": len(pats), "D": round(D, 4),
           "D_ci_low": round(float(np.percentile(boot, 2.5)), 4), "D_ci_high": round(float(np.percentile(boot, 97.5)), 4),
           "null_D_mean": round(float(np.mean(null)), 4), "null_D_95th": round(float(np.percentile(null, 95)), 4),
           "p_perm": (1 + int(np.sum(np.array(null) >= D))) / (1 + N_PERM),
           "best_bacc_lower": round(0.5 + 0.5 * D, 3), "best_bacc_upper": round(0.5 + 0.5 * np.sqrt(D), 3)}
    Z = np.vstack([A, B])
    lab = np.r_[np.ones(len(A), int), np.zeros(len(B), int)]
    g = np.r_[subj[pos], subj[neg]]
    row["loso_bacc_logistic"] = round(loso_bacc(Z, lab, g, "logistic"), 3)
    row["loso_bacc_rf"] = round(loso_bacc(Z, lab, g, "rf"), 3)
    return row


def screen(X, meta, boot_mode):
    Zd = PCA(10, random_state=0).fit_transform(rank_normal(X.to_numpy(float)))
    rng = np.random.default_rng(2026)
    sets = dict((k, pairs(meta, v, rng)) for k, v in LEADS.items())
    sets["FoG (positive control)"] = fog_pairs(meta, rng)
    rows = []
    for lab, (pos, neg) in sets.items():
        if len(pos) < 30:
            continue
        r = analyse(Zd, meta, pos, neg, rng, boot_mode)
        r["window_set"] = lab
        rows.append(r)
        print(boot_mode, r, flush=True)
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    rebuild()
    X, meta = windows()
    screen(X, meta, "subsample").to_csv(os.path.join(OUT, "B1_bounds_defog_rebuilt_labels.csv"), index=False)
    screen(X, meta, "patientboot").to_csv(os.path.join(OUT, "B1_bounds_defog_rebuilt_labels_patientboot.csv"), index=False)


if __name__ == "__main__":
    main()
