import os, sys, json
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
OUTR = os.path.join(ROOT, "results_devcheck", "robustness"); os.makedirs(OUTR, exist_ok=True)
sys.argv = sys.argv[:1] + ["x"]
import numpy as np, pandas as pd
import devcheck_chancecorr as cc
from devcheck_ctl import m3, m4, mb, cohort_meta, full_ev, load_cues
from devcheck_episodes import weights
k, s = 2, "H"
O, N, S, E, C, DEV = [], [], [], [], [], []
for c in cc.COH[:3]:
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
    Rf = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    os_, ns_, ss_ = [], [], []
    for seed in cc.SEEDS:
        z = cc.load(c, seed); cs = float(z["cstar"]); e = z["esi"]
        q = load_cues(c, seed, list(cc.NAMES)[k]); ks = [x for x in q if x[0] == "burden"]; i, j, w = weights([q[x].mean() for x in ks], cs)
        rng = np.random.default_rng([20261215, seed, cc.COH.index(c), k]); sur = np.zeros((cc.NSUR, ns))
        for v, wt in ((q[ks[i]], 1 - w), (q[ks[j]], w)):
            for r in range(cc.NSUR):
                x = Rf.surrogate_values(ref, v, rng)
                sur[r] += wt * np.bincount(e, weights=m3.timely_flags(ev, x[Rf.n_ep:].reshape(Rf.back_idx.shape) & Rf.back_ok).astype(float), minlength=ns)
        n = np.bincount(e, weights=z[s + "|null"], minlength=ns); assert np.allclose(sur.mean(0), n)
        os_.append(np.bincount(e, weights=z[s + "|obs"], minlength=ns)); ns_.append(n); ss_.append(sur)
        print(c, seed, "ok", flush=True)
    ep = np.bincount(e, minlength=ns).astype(float); keep = ep > 0
    DEV.append(np.stack([x[:, keep] - y[keep] for x, y in zip(ss_, ns_)]));O.append(np.mean(os_, 0)[keep]); N.append(np.mean(ns_, 0)[keep]); S.append(np.mean(ss_, 0)[:, keep]); E.append(ep[keep]); C += [c] * int(keep.sum())
O, N, E = map(np.concatenate, (O, N, E)); S = np.concatenate(S, axis=1); C = np.array(C); DEV = np.concatenate(DEV, axis=2); np.save(os.path.join(OUTR, "participant_variation_perseed_dev.npy"), DEV)
np.savez(os.path.join(OUTR, "participant_variation_draws.npz"), O=O, N=N, S=S, E=E, C=C)
d = O - N; ds = S - N if os.environ.get("NULL") == "indep" else DEV.reshape(-1, DEV.shape[2])
Q = (d ** 2).sum(); Qs = (ds ** 2).sum(1)
rate, rates = 100 * d / E, 100 * ds / E
sdw = lambda r: np.sqrt(np.average(r ** 2, weights=E, axis=-1))
res = {"participants": len(E), "Q obs": Q, "Q null median": np.median(Qs), "Q null 95th": np.quantile(Qs, .95), "p": ((Qs >= Q).sum() + 1) / (len(Qs) + 1),
       "SD pp obs": sdw(rate), "SD pp null median": np.median(sdw(rates)), "SD null 95th": np.quantile(sdw(rates), .95), "SD null 2.5": np.quantile(sdw(rates), .025),
       "share positive obs": (d > 0).mean(), "share positive null median": np.median((ds > 0).mean(1)), "share null 2.5": np.quantile((ds > 0).mean(1), .025), "share null 97.5": np.quantile((ds > 0).mean(1), .975),
       "p share (one-sided)": (((ds > 0).mean(1) >= (d > 0).mean()).sum() + 1) / (len(ds) + 1)}
for c in cc.COH[:3]:
    m = C == c; Qc = (d[m] ** 2).sum(); Qsc = (ds[:, m] ** 2).sum(1)
    res[f"{c} n"] = int(m.sum()); res[f"{c} share positive"] = (d[m] > 0).mean(); res[f"{c} p_het"] = ((Qsc >= Qc).sum() + 1) / (len(Qsc) + 1)
    res[f"{c} SD obs"] = np.sqrt(np.average(rate[m] ** 2, weights=E[m])); res[f"{c} SD null median"] = np.median(np.sqrt(np.average(rates[:, m] ** 2, weights=E[m], axis=1)))
pd.Series(res).to_csv(os.path.join(OUTR, "participant_variation_" + os.environ.get("NULL", "corr") + ".csv"))
for kk, v in res.items(): print(kk, ":", round(float(v), 4))
