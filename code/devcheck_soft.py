import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import time, pickle
from devcheck_ctl import ARGS, ROOT, np, m3, mx5, HD, H_, fold_scores
from devcheck_onset import SHIFTS, shifted_labels
from sklearn.ensemble import HistGradientBoostingClassifier

OUT = os.path.join(ROOT, "results_devcheck", "soft")
W = np.array([1, 2, 3, 2, 1]) / 9
MODELS = ("H-soft", "HGB-D-soft", "H-wide")


def fit(sub):
    def f(X, y, rows, pred_idx, seed):
        pp, pn = y[:, 0], y[:, 1]
        if sub:
            pos, neg = rows[pp[rows] > 0], rows[pp[rows] == 0]
            if len(neg) > m3.NOFOG_RATIO * len(pos):
                neg = np.random.default_rng(seed).choice(neg, m3.NOFOG_RATIO * len(pos), replace=False)
            rows = np.sort(np.r_[pos, neg])
        a, b = pp[rows] > 0, pn[rows] > 0
        hard = np.where(a, 1, 0); both = rows[a & b]
        tr, yt = np.r_[rows, both], np.r_[hard, np.zeros(len(both), int)]
        p = np.where(yt == 1, pp[tr], pn[tr]); n = p.sum()
        w = np.where(yt == 1, n / (2 * max(p[yt == 1].sum(), 1)), n / (2 * max(p[yt == 0].sum(), 1))) * p
        clf = HistGradientBoostingClassifier(random_state=seed).fit(np.asarray(X[tr], np.float32), yt, sample_weight=w)
        P = clf.predict_proba(np.asarray(X[pred_idx], np.float32))
        return P[:, list(clf.classes_).index(1)], None
    return f


def shares(meta, weights):
    pre, oth, nor = np.zeros(len(meta)), np.zeros(len(meta)), np.zeros(len(meta))
    for d, w in zip(SHIFTS, weights):
        if w == 0:
            continue
        y4 = m3.relabel(meta, shifted_labels(meta, d))
        pre += w * (y4 == 1); oth += w * (y4 > 1); nor += w * (y4 == 0)
    return tuple(np.round(z, 12) for z in (pre, oth, nor))


def targets(meta, weights=W):
    pre, oth, nor = shares(meta, weights)
    return {"H-soft": (pre, nor), "HGB-D-soft": (np.round(pre + oth, 12), nor), "H-wide": ((pre > 0).astype(float), ((nor == 1) & (pre == 0)).astype(float))}


def run(c, seed, subjects=None):
    parts = mx5.cohort_parts(c); meta, X = parts["meta"], parts["X_h"]; groups = meta["subject"].to_numpy(); elig = meta["pos"].to_numpy() >= mx5.CTX - 1
    Y = targets(meta); f = fit(c == "twente"); d = os.path.join(OUT, c, f"seed{seed}"); os.makedirs(d, exist_ok=True)
    for s in (np.unique(groups) if subjects is None else subjects):
        for m in MODELS:
            fn = os.path.join(d, f"{m}_{s}.pkl")
            if os.path.exists(fn):
                continue
            t0 = time.time(); te = np.flatnonzero(groups == s); pp, pn = Y[m]
            oof, tr, test, _ = mx5.nested_scores(f, X, np.column_stack([pp, pn]), elig & (pp + pn > 0), groups, np.unique(groups[groups != s]), te, seed)
            pickle.dump({"subject": s, "test_idx": te, "tr_all": tr, "oof": oof, "test_score": test, "seconds": time.time() - t0}, open(fn + ".tmp", "wb"), protocol=4); os.replace(fn + ".tmp", fn)
            print(time.strftime("%H:%M:%S"), c, seed, "patient", s, m, f"{time.time() - t0:.0f} s", flush=True)


def selftest(c, seed=42):
    parts = mx5.cohort_parts(c); meta, X = parts["meta"], parts["X_h"]; groups = meta["subject"].to_numpy(); elig = meta["pos"].to_numpy() >= mx5.CTX - 1
    s = np.unique(groups)[0]; Y = targets(meta, (0, 0, 1, 0, 0)); g = fold_scores(c, seed, s); te = np.flatnonzero(groups == s)
    for m, n in (("H-soft", H_), ("HGB-D-soft", HD)):
        pp, pn = Y[m]; oof, tr, test, _ = mx5.nested_scores(fit(c == "twente"), X, np.column_stack([pp, pn]), elig & (pp + pn > 0), groups, np.unique(groups[groups != s]), te, seed)
        print(c, m, "weight on shift 0 reproduces the stored scores:", bool(np.array_equal(oof, g[n][0]) and np.array_equal(test, g[n][1])), float(np.abs(oof - g[n][0]).max()), flush=True)
    Z = targets(meta)
    for m, (pp, pn) in Z.items():
        print(c, m, "windows positive, negative, both:", int((pp > 0).sum()), int((pn > 0).sum()), int(((pp > 0) & (pn > 0)).sum()))


if __name__ == "__main__":
    if ARGS[0] == "selftest":
        selftest(ARGS[1])
    else:
        run(ARGS[0], int(ARGS[1]))
