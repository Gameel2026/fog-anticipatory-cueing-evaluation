import os, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, ROOT)
REPS, WORK = int(sys.argv[1]), int(sys.argv[2]); ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else None
sys.argv = sys.argv[:1]
import pickle
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
import precheck6_bayes_bound as b

TARGET = {"Stanford": (7, 456), "ABC": (23, 378), "FoG-STAR": (16, 274)}
SOURCE = ("tdcsfog", "daphnet", "multimodal", "defog")
NB, NN = 100, 200
OUTR = os.path.join("results_devcheck", "replication")
CK = {}


def load(c):
    if c not in CK:
        meta = pickle.load(open(f"results_mx4/{c}/checkpoints/cohort.pkl", "rb"))[0].reset_index(drop=True)
        if "run" not in meta:
            meta["run"] = 1
        X = np.nan_to_num(np.asarray(np.load(f"results_mx4/{c}/checkpoints/features_F4.npy", mmap_mode="r")[:, :72], float))
        P = [b.pairs(meta, b.LEADS["lead 1-2 s"], np.random.default_rng(2026 + i)) for i in range(5)]
        CK[c] = X, meta["subject"].to_numpy(), P
    return CK[c]


def rep(c, tgt, r):
    X, S, P = load(c); npt, npr = TARGET[tgt]
    rng = np.random.default_rng([r, SOURCE.index(c), list(TARGET).index(tgt)])
    pos, neg = P[rng.integers(len(P))]; sp = S[pos]; pats = np.unique(sp); k = min(npt, len(pats))
    for tries in range(1, 2001):
        pick = rng.choice(pats, k, replace=False); pool = np.flatnonzero(np.isin(sp, pick))
        if len(pool) >= npr:
            break
    else:
        return None
    i = np.sort(rng.choice(pool, npr, replace=False)); pos, neg, sp = pos[i], neg[i], sp[i]
    w = np.flatnonzero(np.isin(S, pick)); at = np.full(len(S), -1); at[w] = np.arange(len(w))
    Z = PCA(10, random_state=0).fit_transform(b.rank_normal(X[w])); A, B = Z[at[pos]], Z[at[neg]]
    n = len(A); T = minimum_spanning_tree(squareform(pdist(np.vstack([A, B])))).tocoo()
    d = lambda lab: max(0.0, 1.0 - np.sum(lab[T.row] != lab[T.col]) * 2 * n / (2.0 * n * n))
    D = d(np.r_[np.zeros(n, bool), np.ones(n, bool)]); null = []
    for _ in range(NN):
        sw = rng.random(n) < 0.5; null.append(d(np.r_[sw, ~sw]))
    u = np.unique(sp); ix = {p: np.flatnonzero(sp == p) for p in u}; sub, boot = [], []
    for _ in range(NB):
        j = np.concatenate([ix[p] for p in rng.choice(u, max(2, int(round(0.8 * len(u)))), replace=False)]); sub.append(b.fr_divergence(A[j], B[j]))
        j = np.concatenate([ix[p] for p in rng.choice(u, len(u), replace=True)]); boot.append(b.fr_divergence(A[j], B[j]))
    n95 = np.percentile(null, 95); sl, bl = np.percentile(sub, 2.5), np.percentile(boot, 2.5)
    return {"source": c, "size of": tgt, "rep": r, "participants": k, "participants with pairs": len(u), "pairs": n, "draws tried": tries, "D": D, "null95": n95,
            "sub_lo": sl, "boot_lo": bl, "pass subsample": sl > n95, "pass bootstrap": bl > n95, "D above null95": D > n95}


if __name__ == "__main__":
    t0 = time.time(); rows = []
    for c in SOURCE:
        if ONLY and c not in ONLY:
            continue
        J = [(c, t, r) for t in TARGET for r in range(REPS)]
        chunks = [J[i::WORK] for i in range(WORK)]
        res = Parallel(WORK)(delayed(lambda ch: [rep(*a) for a in ch])(ch) for ch in chunks if ch)
        rows += [x for ch in res for x in ch if x is not None]; print(c, f"{time.time() - t0:.0f} s", flush=True)
    R = pd.DataFrame(rows); tag = "" if REPS >= 100 else "_test"
    R.to_csv(os.path.join(OUTR, f"screen_size_reps{tag}.csv"), index=False)
    G = R.groupby(["source", "size of"], sort=False).agg(reps=("rep", "size"), participants=("participants", "first"), pairs=("pairs", "first"), draws=("draws tried", "mean"), D_median=("D", "median"),
        D_p5=("D", lambda v: v.quantile(.05)), D_p95=("D", lambda v: v.quantile(.95)), null95=("null95", "median"), pass_sub=("pass subsample", "mean"), pass_boot=("pass bootstrap", "mean"), D_above=("D above null95", "mean")).reset_index()
    obs = {"Stanford": 0.068, "ABC": 0.082, "FoG-STAR": 0.069}
    for t in TARGET:
        U = pd.read_csv(os.path.join(OUTR, f"screen_uniform_{ {'Stanford': 'stanford', 'ABC': 'abc', 'FoG-STAR': 'fogstar'}[t]}.csv")); obs[t] = float(U.D[0])
    G["observed D of that cohort"] = G["size of"].map(obs)
    G["share of subsamples with D at or below it"] = [float((R[(R.source == a) & (R["size of"] == t)].D <= obs[t]).mean()) for a, t in zip(G.source, G["size of"])]
    G.to_csv(os.path.join(OUTR, f"screen_size_summary{tag}.csv"), index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30); print(G.round(3).to_string(index=False), f"\n{time.time() - t0:.0f} s")
