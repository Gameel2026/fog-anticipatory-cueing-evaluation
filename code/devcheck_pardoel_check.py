import sys, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pywt
import devcheck_pardoel as dp
import mx4_reeval as m4
from fog_pipeline import Config, extract_features


def plain_features(w, fs):
    a = np.array([abs(sum(w[t] * np.exp(-2j * np.pi * k * t / len(w)) for t in range(len(w)))) for k in range(len(w) // 2 + 1)]); f = np.arange(len(a)) * fs / len(w); p = a ** 2; lo, fr = sum(p[(f >= .5) & (f < 3)]), sum(p[(f >= 3) & (f <= 8)]); ca, cd = pywt.dwt(w, "haar")
    return np.array([p.sum(), f[np.argmax(a)], a.max(), a.min(), a.mean(), lo, fr, fr / lo, np.var(cd, ddof=1), np.var(ca, ddof=1), cd.max(), cd.min(), cd.mean(), ca.max(), ca.min(), ca.mean(), (cd ** 2).max(), (cd ** 2).min(), (cd ** 2).mean(), (ca ** 2).max(), (ca ** 2).min(), (ca ** 2).mean()])


def plain_relief(X, y, pick, k):
    X = X / (X.max(0) - X.min(0)); w = np.zeros(X.shape[1])
    for q in pick:
        d = np.abs(X - X[q]).sum(1)
        for v in (False, True):
            c = [j for j in np.argsort(d, kind="stable") if y[j] == v and j != q][:k]; w += (1 if v != y[q] else -1) * np.mean([np.abs(X[j] - X[q]) for j in c], axis=0) / len(pick)
    return w


def windows(c):
    Z = np.load(f"{dp.DATA}/{c}.npz"); meta, sig, info = m4.build(c); fs = int(Z["fs"]); X = np.load(f"{dp.DATA}/{c}_published.npy", mmap_mode="r"); M = np.load(f"{dp.DATA}/{c}_main.npy", mmap_mode="r"); st = np.flatnonzero(np.r_[True, np.diff(Z["sid"]) != 0]); E = Z["episodes"]; r = np.random.default_rng(1); key = list(sig); worst = 0; wm = 0; ty = 0; bys = {}
    for k in key:
        bys.setdefault(k[0], []).append(k)
    seen = {}
    for s, i in enumerate(st):
        p = int(Z["subj"][i]); j = seen.get(p, 0); seen[p] = j + 1; x = sig[bys[p][j]]; e = Z["end"][Z["sid"] == s]; assert e[-1] <= len(x) and len(x) - e[-1] < 0.2 * fs + 1
        if s % max(1, len(st) // 12) == 0:
            for q in r.choice(len(e), 3, replace=False):
                w = x[e[q] - fs:e[q]].astype(float); f = np.concatenate([plain_features(w[:, a], fs) for a in range(w.shape[1])]); v = X[i + q]; worst = max(worst, np.max(np.abs(f - v) / (np.abs(f) + 1e-3 * np.abs(f).max() + 1e-9))); g = np.hstack([extract_features(w[None, :, a:a + 3], Config(fs=fs, causal_filter=True, nfft=max(256, 2 ** int(np.ceil(np.log2(fs)))))).to_numpy(float) for a in range(0, w.shape[1], 3)])[0]; wm = max(wm, np.max(np.abs(g - M[i + q]) / (np.abs(g) + 1e-3 * np.abs(g).max() + 1e-9)))
        lab = np.zeros(len(x) + 1, int)
        for ep in E[E[:, 0] == s]:
            lab[max(0, ep[4] - 2 * fs):ep[4]] = np.maximum(lab[max(0, ep[4] - 2 * fs):ep[4]], 1); lab[ep[4]:ep[5]] = 2
        y = np.array([(lab[a - fs:a] > 0).all() for a in e]); ty += (y != Z["y"][Z["sid"] == s]).sum(); assert np.array_equal(lab[e - 1] == 2, Z["fog"][Z["sid"] == s])
    print(c, "windows", len(X), "target windows", int(Z["y"].sum()), "labels that differ from the plain rule", ty, "| largest relative difference, published features", f"{worst:.1e}", "main features", f"{wm:.1e}")


def learner():
    r = np.random.default_rng(0); n = 1500; y = r.random(n) < 0.15; X = r.normal(size=(n, 8)); X[:, 2] += 1.5 * y; X[:, 5] += 0.8 * y; X = X.astype(np.float32); m, k = 40, 20
    pick = np.random.default_rng(7).choice(n, m, replace=False); a, b = dp.relief(X, y, np.random.default_rng(7), k, m), plain_relief(X.astype(float), y, pick, k); print("Relief-F, fast against plain", f"{np.abs(a - b).max():.1e}", "ranking", np.argsort(-a)[:3])
    s, info = dp.rusboost(X, y, X, np.random.default_rng(4), 100); s2, _ = dp.rusboost(X, y, X, np.random.default_rng(4), 100); assert np.array_equal(s, s2) and (info[:, 1] == 11).all() and (info[:, 2] == 2 * y.sum()).all(); Xt = r.normal(size=(4000, 8)); yt = r.random(4000) < 0.15; Xt[:, 2] += 1.5 * yt; Xt[:, 5] += 0.8 * yt; z = dp.rusboost(X, y, Xt.astype(np.float32), np.random.default_rng(4))[0] > 0
    from imblearn.ensemble import RUSBoostClassifier; from sklearn.tree import DecisionTreeClassifier
    q = RUSBoostClassifier(estimator=DecisionTreeClassifier(max_leaf_nodes=6), n_estimators=100, learning_rate=1.0, algorithm="SAMME", random_state=0).fit(X, y).predict(Xt); f = lambda p: (round(p[yt].mean(), 3), round((~p[~yt]).mean(), 3)); print("trees 100, splits per tree 5, balanced samples, repeatable; synthetic test sensitivity and specificity: own", f(z), "imbalanced-learn SAMME", f(q))


learner() if AR[0] == "learner" else windows(AR[0])
