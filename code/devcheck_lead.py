import os, sys, json, time
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
coh_arg, seeds_arg = sys.argv[1], sys.argv[2]
sys.argv = sys.argv[:1] + ["x"]
import numpy as np, pandas as pd
import devcheck_chancecorr as cc
from devcheck_ctl import m3, m4, mb, cohort_meta, full_ev, load_cues, OUTC
from devcheck_episodes import weights
OUT = os.path.join(ROOT, "results_devcheck", "robustness", "lead"); os.makedirs(OUT, exist_ok=True)
BANDS = {"1-2 s": (2, 4), "2.5-4 s": (5, 8)}


def split(ev, bk):
    pre, streak, new = m3.onset_state(ev, bk)
    base = pre & new
    return {b: base & (streak >= lo) & (streak <= hi) for b, (lo, hi) in BANDS.items()}


for c in coh_arg.split(","):
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
    Rf = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    for seed in [int(x) for x in seeds_arg.split(",")]:
        f = os.path.join(OUT, f"{c}_seed{seed}.npz")
        if os.path.exists(f): continue
        t0 = time.time(); z = cc.load(c, seed); cs = float(z["cstar"]); out = {}
        for k, (n, s) in enumerate(cc.NAMES.items()):
            if s == "A": continue
            q = load_cues(c, seed, n); ks = [x for x in q if x[0] == "burden"]; i, j, w = weights([q[x].mean() for x in ks], cs)
            mix = [(q[ks[i]], 1 - w), (q[ks[j]], w)]
            obs = {b: np.zeros(len(ev.es)) for b in BANDS}; nul = {b: np.zeros(len(ev.es)) for b in BANDS}
            for v, wt in mix:
                bk = np.where(ev.back >= 0, v[np.maximum(ev.back, 0)], False)
                for b, fl in split(ev, bk).items(): obs[b] += wt * fl
            rng = np.random.default_rng([20261215, seed, cc.COH.index(c), k])
            for v, wt in mix:
                for _ in range(cc.NSUR):
                    x = Rf.surrogate_values(ref, v, rng)
                    for b, fl in split(ev, x[Rf.n_ep:].reshape(Rf.back_idx.shape) & Rf.back_ok).items(): nul[b] += wt * fl
            for b in BANDS:
                nul[b] /= cc.NSUR; out[f"{s}|{b}|obs"], out[f"{s}|{b}|null"] = obs[b], nul[b]
            so, sn = sum(obs.values()), sum(nul.values())
            print(c, seed, s, "obs match", np.allclose(so, z[s + "|obs"]), "null match", np.allclose(sn, z[s + "|null"]), flush=True)
        out["esi"] = z["esi"]; out["hours"] = z["hours"]; np.savez(f, **out)
        print(c, seed, "min", round((time.time() - t0) / 60, 1), flush=True)
