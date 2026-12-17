import os, sys, json, pickle
import numpy as np, pandas as pd
from scipy.stats import norm
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
import mx3_twente as m3, mx4_reeval as m4
c = "fogstar"
meta = m4.build(c)[0]
ev = m3.Ev(meta, meta["y2"].to_numpy(), np.arange(len(meta)))
refs = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
r = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["coverage_%"]
cue = pickle.load(open(os.path.join(m4.OUT, c, "checkpoints", "run_F4_pre8_seed42.pkl"), "rb"))["cues"]["controller"]
rng = np.random.default_rng([20261217, 42, 1])
obs = m3.fast_metrics(ev, cue)["coverage_%"]
v = np.array([refs._metrics(refs.surrogate_values(r, cue, rng))["coverage_%"] for _ in range(10000)])
p = (1 + int((v >= obs).sum())) / 10001
H = pd.read_csv(os.path.join(ROOT, "results_devcheck", "surr10k", "holm_families_seed42_10000.csv"))
Dm = H[H.family == "D"].reset_index(drop=True); k = Dm.index[(Dm.cohort == "FoG-STAR") & (Dm.hypothesis == "K1 detection")][0]
base = Dm["p_raw_10000"].fillna(1.0).to_numpy()
def adj(x):
    b = base.copy(); b[k] = x; return m3.holm(b)[k]
lo, hi = 1e-6, 0.05
for _ in range(60):
    mid = (lo + hi) / 2; lo, hi = (mid, hi) if adj(mid) <= 0.05 else (lo, mid)
sd = v.std(ddof=1); ep = int(ev.counts(cue)["episodes"].sum())
need = np.quantile(v, 1 - lo) - v.mean()
res = {"reference": r, "observed": obs, "p_10000": p, "null mean": v.mean(), "null sd": sd, "raw p needed for Holm": lo,
       "MDE 80% Holm (normal)": (norm.ppf(1 - lo) + norm.ppf(0.8)) * sd, "MDE 80% p<=.05": (norm.ppf(0.95) + norm.ppf(0.8)) * sd, "episodes": ep, "one episode pp": 100 / ep}
pd.Series(res).to_csv(os.path.join(ROOT, "results_devcheck", "surr10k", "fogstar_k1_mde_10000.csv"))
for a, b in res.items(): print(a, b)
