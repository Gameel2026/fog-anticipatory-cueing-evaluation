import os, sys, time, pickle
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from sklearn.tree import DecisionTreeClassifier
import devcheck_replication as dr
import mx4_reeval as m4
from fast_features import fast_extract
from fog_pipeline import Config
from joblib import Parallel, delayed

COH = ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc")
OUT = os.path.join("results_devcheck", "pardoel"); DATA = os.path.join(OUT, "data"); DEC = os.path.join(OUT, "decisions")
NF = (5, 10, 15, 20, 25, 30); TREES, LEAVES, KNN, UPD = 100, 6, 200, 2000
POOLS = ("published", "main")


def ends(n, fs):
    k = np.arange(5 * (n - fs) // fs + 2); e = fs + k * fs // 5; return e[e <= n]


def signal_features(w, fs):
    A = np.abs(np.fft.rfft(w, axis=1)); P = A ** 2; f = np.fft.rfftfreq(w.shape[1], 1 / fs); lo, fr = P[:, (f >= 0.5) & (f < 3)].sum(1), P[:, (f >= 3) & (f <= 8)].sum(1)
    d, a = (w[:, ::2] - w[:, 1::2]) / np.sqrt(2), (w[:, ::2] + w[:, 1::2]) / np.sqrt(2)
    F = [P.sum(1), f[A.argmax(1)], A.max(1), A.min(1), A.mean(1), lo, fr, fr / (lo + 1e-12)] + [v.var(1, ddof=1) for v in (d, a)] + [g(v, axis=1) for v in (d, a) for g in (np.max, np.min, np.mean)] + [g(v ** 2, axis=1) for v in (d, a) for g in (np.max, np.min, np.mean)]
    return np.column_stack(F)


def extract(x, e, fs, pool):
    cfg = Config(fs=fs, causal_filter=True, nfft=max(256, 2 ** int(np.ceil(np.log2(fs))))); out = []
    for i in range(0, len(e), 4000):
        w = x[(e[i:i + 4000, None] - fs) + np.arange(fs)].astype(np.float64)
        out.append(np.hstack([signal_features(w[:, :, a], fs) for a in range(w.shape[2])]) if pool == "published" else fast_extract(w, cfg))
    return np.nan_to_num(np.vstack(out)).astype(np.float32)


def episodes(lab, y2, W):
    r, q = m4.runs_of(lab == 2), m4.runs_of(y2 == 2); out = []
    for s, t in q:
        a = min(i for i, j in r if j > s * W and i < (s + 1) * W); b = max(j for i, j in r if j > (t - 1) * W and i < t * W); out.append((a, b))
    assert all(p[1] <= n[0] for p, n in zip(out[:-1], out[1:])); return out


def last_transition(act):
    walk, still = act == 2, np.isin(act, (0, 1, 3)); seen = np.maximum.accumulate(np.where(walk | still, np.arange(len(act)), -1)); prev = np.r_[-1, seen[:-1]]; return np.flatnonzero(walk & (prev >= 0) & still[np.maximum(prev, 0)])


def build(c, jobs=6):
    os.makedirs(DATA, exist_ok=True); f = os.path.join(DATA, f"{c}.npz")
    if os.path.exists(f):
        return
    t0 = time.time(); meta, sig, info = m4.build(c); fs = info["fs"]; W = fs // 2; M = {k: g for k, g in meta.reset_index(drop=True).groupby(["subject", "seg"], sort=False)}; J, S, E, codes = [], [], [], {}
    for r in m4.COHORTS[c]["load"]():
        for k, (a, b) in enumerate(m4.runs_of(r["lab"] != 0)):
            if b - a < 3 * W:
                continue
            key = (r["subject"], r["run"] * 100000 + k); g = M.pop(key); x = sig[key]; n = len(x); assert n == len(g) * W and np.abs(m4.bandpass(r["x"][a:b], Config(fs=fs, causal_filter=True))[:n] - x).max() < 1e-5 * x.std(); lab, act = r["lab"][a:a + n], r["act"][a:a + n]; ep = episodes(lab, g.y2.to_numpy(), W); fog, pre = np.zeros(n + 1), np.zeros(n + 1)
            for i, j in ep:
                fog[i + 1:j + 1] = 1; pre[max(0, i - 2 * fs) + 1:i + 1] = 1
            e = ends(n, fs); tc = np.cumsum((fog > 0) | (pre > 0)); y = tc[e] - tc[e - fs] == fs; tr = np.full(len(e), -1)
            if c == "fogstar":
                for q in last_transition(act):
                    tr[e > q] = np.searchsorted(e, q + fs)
            el = np.array([codes.setdefault(str(v), len(codes)) for v in r["element"][a:a + n][e - 1]]); ar = np.repeat(g.act_ref.to_numpy(), W)[e - 1]
            S.append(dict(subj=np.full(len(e), r["subject"]), sid=np.full(len(e), len(S)), end=e, y=y, fog=fog[e] > 0, element=el, act=ar, tr=tr)); E += [(len(S) - 1, r["subject"], np.searchsorted(e, i, side="right"), np.searchsorted(e, j, side="right"), i, j, len(e)) for i, j in ep]; J.append((x, e))
    assert not M; Z = {k: np.concatenate([s[k] for s in S]) for k in S[0]}; E = np.array(E)
    for p in POOLS:
        np.save(os.path.join(DATA, f"{c}_{p}.npy"), np.vstack(Parallel(n_jobs=jobs)(delayed(extract)(x, e, fs, p) for x, e in J)))
    np.savez(f, **Z, episodes=E, fs=fs); q = pd.DataFrame(E).groupby(1).size(); print(f"{c}: {len(Z['y'])} windows, {len(E)} episodes, {len(q)} participants with episodes, data and features {time.time() - t0:.0f} s", flush=True)


def relief(X, y, rng, k=KNN, m=UPD):
    r = X.max(0) - X.min(0); Q = (X / np.where(r > 0, r, 1)).astype(np.float64); n = len(y); pick = rng.choice(n, min(m, n), replace=False); C = [np.flatnonzero(y == v) for v in (False, True)]; w = np.zeros(X.shape[1])
    for i in range(0, len(pick), 100):
        q = pick[i:i + 100]
        for v in (0, 1):
            D = cdist(Q[q], Q[C[v]], "cityblock"); own = y[q] == bool(v); z = np.flatnonzero(own); D[z, np.searchsorted(C[v], q[z])] = np.inf; kk = min(k, len(C[v]) - 1); nb = C[v][np.argpartition(D, kk - 1, axis=1)[:, :kk]]
            for a in range(len(q)):
                w += (-1 if own[a] else 1) * np.abs(Q[nb[a]] - Q[q[a]]).mean(0)
    w = w / len(pick); w[r == 0] = -np.inf; return w


def rusboost(X, y, Xt, rng, trees=TREES):
    n = len(y); C = [np.flatnonzero(y == v) for v in (False, True)]; m = min(map(len, C)); d = np.full(n, 1 / n); s, info = np.zeros((len(Xt), 2)), []; j = y.astype(int); i = np.arange(n)
    for _ in range(trees):
        q = np.concatenate([rng.choice(c, m, replace=False) for c in C]); t = DecisionTreeClassifier(max_leaf_nodes=LEAVES, random_state=int(rng.integers(2 ** 31))).fit(X[q], y[q], sample_weight=d[q] / d[q].sum()); h = t.predict_proba(X)[i, j]
        e = float(np.clip(d @ (1 - h), 1e-10, 1 - 1e-10)); b = e / (1 - e); d = d * b ** h; d /= d.sum(); s += np.log(1 / b) * t.predict_proba(Xt); info.append((e, t.tree_.node_count, len(q)))
    return s[:, 1] - s[:, 0], np.array(info)


CONF = {"a": ("published", 5, (42, 1, 2, 3, 4)), "b": ("published", 15, (42,)), "c": ("main", 5, (42,)), "d": ("main", 30, (42,))}


def path(c, pool, seed, s, k):
    return os.path.join(DEC, c, f"{pool}_seed{seed}_{s}_{k}.pkl")


def store(o, f):
    os.makedirs(os.path.dirname(f), exist_ok=True); pickle.dump(o, open(f + ".tmp", "wb"), protocol=4); os.replace(f + ".tmp", f)


def fold(c, pool, seed, s, k, save=True):
    f, g = path(c, pool, seed, s, f"n{k}"), path(c, pool, seed, s, "rank")
    if save and os.path.exists(f):
        return
    Z = np.load(os.path.join(DATA, f"{c}.npz")); X = np.load(os.path.join(DATA, f"{c}_{pool}.npy"), mmap_mode="r"); subj, y = Z["subj"], Z["y"]; te = np.flatnonzero(subj == s); tr = np.flatnonzero(subj != s); assert not set(subj[tr]) & set(subj[te]) and len(tr) + len(te) == len(subj); yy = y[tr]
    if save and os.path.exists(g):
        o = pickle.load(open(g, "rb"))["rank"]
    else:
        t = time.time(); w = relief(np.asarray(X[tr]), yy, np.random.default_rng([seed, int(s), 1])); o = np.argsort(-w, kind="stable")[:30]
        if save:
            store({"rank": o, "weights": w, "s": time.time() - t}, g)
    t = time.time(); z, info = rusboost(np.asarray(X[tr][:, o[:k]]), yy, np.asarray(X[te][:, o[:k]]), np.random.default_rng([seed, int(s), 2, k])); r = {"te": te, "score": z.astype(np.float32), "info": info, "s": time.time() - t, "features": o[:k]}
    if save:
        store(r, f)
    return r


def split_pilot():
    for p in POOLS:
        for s in range(1, 11):
            f = os.path.join(DEC, "daphnet", f"{p}_seed42_{s}.pkl"); r = pickle.load(open(f, "rb")); store({"rank": r["rank"], "weights": r["weights"], "s": r["relief_s"]}, path("daphnet", p, 42, s, "rank")); [store({"te": r["te"], "score": r[k]["score"], "info": r[k]["info"], "s": r[k]["s"], "features": r["rank"][:k]}, path("daphnet", p, 42, s, f"n{k}")) for k in NF]


def run(which, cohorts, jobs):
    for q in which:
        p, k, seeds = CONF[q]
        for sd in seeds:
            T = [(c, p, sd, int(s), k) for c in cohorts for s in np.unique(np.load(os.path.join(DATA, f"{c}.npz"))["subj"])]; T = [t for t in T if not os.path.exists(path(*t[:4], f"n{k}"))]; t0 = time.time(); Parallel(n_jobs=jobs, batch_size=1)(delayed(fold)(*t) for t in T); print(time.strftime("%H:%M:%S"), "configuration", q, "seed", sd, len(T), "folds", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    if AR[0] == "data":
        [build(c, int(AR[2])) for c in AR[1].split(",")]
    elif AR[0] == "split":
        split_pilot()
    else:
        run(AR[1], AR[2].split(",") if len(AR) > 3 else ("tdcsfog", "defog", "multimodal", "abc", "fogstar", "daphnet", "stanford"), int(AR[-1]))
