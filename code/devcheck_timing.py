import os, sys, time, json, pickle
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
sys.argv = [sys.argv[0]]
import numpy as np, pandas as pd, psutil
psutil.Process().cpu_affinity([2])
from scipy import signal
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
import mx4_reeval as m4, mx5_anticipation as mx5
import mx_det
from fast_features import fast_extract
from fog_pipeline import Config
from fog_study import hysteresis

FS, W = 128, 64
cfg = Config(fs=FS, causal_filter=True)
meta, sig, info = m4.build("tdcsfog")
F4 = np.load("results_mx4/tdcsfog/checkpoints/features_F4.npy", mmap_mode="r"); DET = np.load("results_mx4/tdcsfog/checkpoints/features_DET.npy", mmap_mode="r")
y = meta.y2.to_numpy() == 2; rng = np.random.default_rng(0); rows = np.sort(rng.choice(len(meta), min(30000, len(meta)), replace=False))
X = np.asarray(F4[rows], np.float32); D = np.asarray(DET[rows], np.float32); XH = np.hstack([X, D])
rf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=0).fit(X[:, :23], y[rows]); hg = HistGradientBoostingClassifier(random_state=0, early_stopping=False).fit(XH, y[rows])
key = max(sig, key=lambda k: len(sig[k])); s = np.asarray(sig[key], np.float64); n = min(len(s) // W, 400)
sos = signal.butter(4, [0.5, 20], btype="bandpass", fs=FS, output="sos"); zi = np.zeros((sos.shape[0], 2, 3))
mb = pd.DataFrame({"subject": 0, "seg": 0, "pos": np.arange(16)})
T = {k: [] for k in ("filter", "window features", "4 s context", "deterioration features", "score D*", "score H", "smoothing and hysteresis")}
hist = np.zeros((16, 72), np.float32); buf = np.zeros((16 * W, 3), np.float32); ps = [0.0] * 8


def tick(k, f):
    a = time.perf_counter(); r = f(); T[k].append(1000 * (time.perf_counter() - a)); return r


for i in range(n):
    raw = s[i * W:(i + 1) * W]
    f, zi = tick("filter", lambda: signal.sosfilt(sos, raw, axis=0, zi=zi))
    x = tick("window features", lambda: fast_extract(f[None].astype(np.float32), cfg))
    hist = np.vstack([hist[1:], x]); buf = np.vstack([buf[W:], f.astype(np.float32)])
    c = tick("4 s context", lambda: np.hstack([x[0], hist[-8:].mean(0), hist[-8:].std(0)]).astype(np.float32)[None])
    d = tick("deterioration features", lambda: mx_det.det_features(mb, {(0, 0): buf}, np.hstack([hist] * 3), FS, [[0, 1, 2]], np.zeros(16, int))[-1:])
    p = tick("score D*", lambda: rf.predict_proba(c[:, :23])[0, 1]); q = tick("score H", lambda: hg.predict_proba(np.hstack([c, d]).astype(np.float32))[0, 1])
    ps = ps[1:] + [q]; tick("smoothing and hysteresis", lambda: hysteresis(np.array([np.mean(ps[-4:])]), 0.5, 0.3))
R = pd.DataFrame({k: {"median ms": np.median(v[20:]), "95th ms": np.percentile(v[20:], 95)} for k, v in T.items()}).T
tot = lambda ks: np.sum([np.array(T[k][20:]) for k in ks], axis=0); com = ["filter", "window features", "4 s context", "smoothing and hysteresis"]
for lab, ks in (("total D*", com + ["score D*"]), ("total H", com + ["deterioration features", "score H"])):
    t = tot(ks); R.loc[lab] = [np.median(t), np.percentile(t, 95)]
os.makedirs("results_devcheck/timing", exist_ok=True); R.to_csv("results_devcheck/timing/per_window_ms.csv"); print(n, "windows; CPU load", psutil.cpu_percent(1)); print(R.round(2).to_string())
