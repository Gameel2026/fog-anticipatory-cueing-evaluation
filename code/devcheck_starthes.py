import os
from devcheck_ctl import np, pd, m3, m4, mx5, mb, HD, H_, D_, A_, OUTC, cohort_meta, full_ev, load_cues
from devcheck_episodes import TYPES, flags, weights
from devcheck_onset import SHIFTS, shifted_labels
from joblib import Parallel, delayed

C, N = "tdcsfog", 2000
NAMES = (D_, HD, H_, A_)
PAIRS = ((H_, D_), (HD, D_), (H_, HD), (A_, D_), (H_, A_))


def one(d):
    meta = cohort_meta(C); ev0 = full_ev(meta); ft = ev0.ftype[ev0.es]; ev = m3.Ev(meta, shifted_labels(meta, d), np.arange(len(meta)))
    assert len(ev.es) == len(ev0.es) and m3.TIMELY_MERGED
    cs = float(pd.read_csv(os.path.join(OUTC, C, "seed42", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy()); rows, con, obs = [], [], {}
    for n in NAMES:
        q = load_cues(C, 42, n); ks = [k for k in q if k[0] == "burden"]; i, j, w = weights([q[k].mean() for k in ks], cs)
        mix = [(q[ks[i]], 1 - w), (q[ks[j]], w)]; obs[n] = sum(w * flags(ev, q)[1].astype(float) for q, w in mix)
        for r, ref in enumerate(("R-ALIGN", "R-STRAT")):
            rng = np.random.default_rng([20261212, d + 2, r]); T = np.zeros((N, len(TYPES[C])))
            for b in range(N):
                for q, w in mix:
                    v = R.surrogate_values(ref, q, rng); t = m3.timely_flags(ev, v[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok)
                    for k in range(T.shape[1]):
                        T[b, k] += w * t[ft == k].mean()
            for k, nm in enumerate(TYPES[C]):
                o = obs[n][ft == k].mean(); z = T[:, k]
                rows.append({"shift": d / 2, "type": nm, "controller": n, "reference": ref, "n": int((ft == k).sum()), "timely": 100 * o, "chance": 100 * z.mean(), "ratio": o / z.mean(), "p": (1 + (z >= o - 1e-12).sum()) / (1 + N)})
    for k, nm in enumerate(TYPES[C]):
        m = ft == k; s, g = np.unique(ev.esubj[m], return_inverse=True); e = np.bincount(g).astype(float)
        for x, o in PAIRS:
            r = mb.invert(np.bincount(g, (obs[x] - obs[o])[m]), e / 100, mc=mx5.N_INV)
            con.append({"shift": d / 2, "type": nm, "contrast": f"{x} - {o}", "patients": len(s), "est": r[0], "lo": r[3], "hi": r[4], "p": r[2]})
    return rows, con, {"shift": d / 2, "moved": float((ev.es != ev0.es)[ft == 0].mean()), "with pre-onset window": int(ev.has_pre[ft == 0].sum())}


if __name__ == "__main__":
    Z = Parallel(n_jobs=3)(delayed(one)(d) for d in SHIFTS)
    A, B = pd.DataFrame([r for z in Z for r in z[0]]), pd.DataFrame([r for z in Z for r in z[1]])
    A.to_csv(os.path.join(OUTC, "start_hesitation_onset_chance_seed42.csv"), index=False); B.to_csv(os.path.join(OUTC, "start_hesitation_onset_contrasts_seed42.csv"), index=False)
    print(pd.DataFrame([z[2] for z in Z]).round(2).to_string(index=False)); print(TYPES[C])
    A["v"] = [f"{t:.1f}/{c:.1f} p{p:.4f}" for t, c, p in zip(A.timely, A.chance, A.p)]; B["v"] = [f"{a:+.1f} [{b:+.1f}, {c:+.1f}] p{p:.3f}" for a, b, c, p in zip(B.est, B.lo, B.hi, B.p)]
    print(A.assign(controller=A.controller.str[:13]).pivot(index=["type", "reference", "controller"], columns="shift", values="v").to_string()); print(B.pivot(index=["type", "contrast"], columns="shift", values="v").to_string())
