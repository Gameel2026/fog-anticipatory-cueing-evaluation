"""Complete controllers trained and tuned on all tdcsfog participants (seed 42), applied to defog without any change. Usage: devcheck_v22transfer.py features | fit NAME | cues RATE    (RATE 128 or 100, NAME H, HGB-D, A, D*)"""
import os, sys, pickle, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]; os.environ["OMP_NUM_THREADS"] = "3"
import numpy as np
from scipy import signal
import mx3_twente as m3, mx4_reeval as m4, mx5_anticipation as mx5, mx_burden as mb, mx_det
from fast_features import fast_extract
from fog_pipeline import Config
SRC, HOME, SEED = "tdcsfog", "defog", 42; OUT = os.path.join("results_devcheck", "v22"); os.makedirs(OUT, exist_ok=True); NAMES = ("H", "HGB-D", "A", "D*")
f_ = lambda *a: os.path.join(OUT, "_".join(str(x) for x in a).replace("*", "star"))


def home_features():
    """Home recordings brought to 128 Hz after the causal filter (32/25), windows unchanged, features with the settings of tdcsfog."""
    meta, sig, _ = m4.build(HOME); meta = meta.reset_index(drop=True); fs, W = 128, 64; S = {k: np.column_stack([signal.resample_poly(np.asarray(x[:, a], float), 32, 25) for a in range(3)]) for k, x in sig.items()}
    w = np.zeros((len(meta), W, 3), np.float32); pos = meta["pos"].to_numpy()
    for (s, g), i in meta.groupby(["subject", "seg"], sort=False).indices.items():
        assert len(S[s, g]) == len(sig[s, g]) // 50 * 64; w[i] = S[s, g].reshape(-1, W, 3)[pos[i]]
    F4 = m3.context(fast_extract(w, Config(fs=fs, causal_filter=True)).astype(np.float32), meta); st = m3.Ev(meta, meta["y2"].to_numpy(), np.arange(len(meta))).seg_start
    np.save(f_("home128_F4.npy"), F4); np.save(f_("home128_DET.npy"), mx_det.det_features(meta, S, F4, fs, [[0, 1, 2]], st)); print("home features", F4.shape, flush=True)


def stored(c):
    meta = m4.build(c)[0].reset_index(drop=True); ck = next(k for k in (os.path.join(r, c, "checkpoints") for r in (m4.OUT, os.environ.get("FEATURES", m4.OUT))) if os.path.exists(os.path.join(k, "features_F4.npy"))); return meta, np.load(os.path.join(ck, "features_F4.npy"), mmap_mode="r"), np.load(os.path.join(ck, "features_DET.npy"), mmap_mode="r")


def fit(n):
    t = time.time(); meta, F, D = stored(SRC); X = np.asarray(F, np.float32) if n in ("A", "D*") else np.hstack([np.asarray(F, np.float32), np.asarray(D, np.float32)]); hm, F1, D1 = stored(HOME); F2, D2 = np.load(f_("home128_F4.npy")), np.load(f_("home128_DET.npy"))
    pick = (lambda f, d: np.asarray(f, np.float32)) if n in ("A", "D*") else (lambda f, d: np.hstack([np.asarray(f, np.float32), np.asarray(d, np.float32)])); m, k = len(X), len(hm); X = np.vstack([X, pick(F2, D2), pick(F1, D1)])
    y2 = meta["y2"].to_numpy(); ok = meta["pos"].to_numpy() >= m4.CTX - 1
    if n in ("HGB-D", "D*"): y = (m3.relabel(meta, y2, 8, m4.POST_W) != 0).astype(int)
    else: y4 = m3.relabel(meta, y2); y = (y4 == 1).astype(int); ok = ok & np.isin(y4, [0, 1])
    pad = lambda a, v: np.r_[a, np.full(2 * k, v, a.dtype)]; g = pad(meta["subject"].to_numpy(), -1); pats = np.unique(meta["subject"]); te = np.arange(m, m + 2 * k)
    oof, tr, s, feats = mx5.nested_scores(m4.fit_predict if n in ("A", "D*") else mx5.hgb_fit(False), X, pad(y, 0), pad(ok, False), g, pats, te, SEED); assert np.array_equal(tr, np.arange(m))
    pickle.dump({"oof": oof, "128": s[:k], "100": s[k:], "feats": feats, "participants": len(pats)}, open(f_("fit", n + ".pkl"), "wb")); print(n, "trained on", len(pats), "participants,", int(ok.sum()), "rows,", f"{time.time() - t:.0f} s", flush=True)


def cues(rate):
    import devcheck_v20cues as v
    meta = m4.build(SRC)[0].reset_index(drop=True); et = m3.Ev(meta, meta["y2"].to_numpy(), np.arange(len(meta))); hm = m4.build(HOME)[0].reset_index(drop=True); ee = m3.Ev(hm, hm["y2"].to_numpy(), np.arange(len(hm))); u, uh = np.random.default_rng(20261210).random(len(meta)), np.random.default_rng(20261210).random(len(hm)); t2 = float(et.zone.mean()); tg = {"primary": t2, "0.05": .05, "0.10": .10, "0.20": .20, "0.30": .30, "0.40": .40}; Q, P = {}, {}
    for n in NAMES:
        z = pickle.load(open(f_("fit", n + ".pkl"), "rb")); A, B = mb.prepare(et, z["oof"], u), mb.prepare(ee, z[rate], uh); T = v.table(et, A, tg)
        for k, t in tg.items():
            p = mb.select(T[k], t); x = mb.cue_at(ee, B[p["smooth"]], p["theta_on"], p["gap"]); q = mb.cue_at(et, A[p["smooth"]], p["theta_on"], p["gap"]); Q[n, "main", k] = (np.packbits(x), len(x)); P[n, k] = dict(p, target=t, lab_cue_on=float(q.mean()), home_cue_on=float(x.mean()))
        print(rate, n, {a: round(b, 4) if isinstance(b, float) else b for a, b in P[n, "primary"].items()}, flush=True)
    pickle.dump({"cues": Q, "points": P}, open(f_("cues", rate + ".pkl"), "wb"))


if __name__ == "__main__":
    {"features": home_features, "fit": lambda: fit(AR[1]), "cues": lambda: cues(AR[1])}[AR[0]]()
