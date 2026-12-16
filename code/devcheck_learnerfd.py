import os
import numpy as np, pandas as pd
from devcheck_ctl import mx5, mb, A_, H_, HD, D_, OUTC, COHORTS, cohort_meta, full_ev, load_cues

SEEDS = (42, 1, 2, 3, 4)
PAIRS = ((H_, A_, "H vs A"), (HD, D_, "HGB-D vs D*"))


def eq_counts(c, seed, ev, si, esi, ns):
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    out = {}
    for n in (A_, H_, HD, D_):
        cu = {k[1]: v for k, v in load_cues(c, seed, n).items() if k[0] == "burden"}
        xs = [float(v.mean()) for v in cu.values()]
        f = lambda v: np.stack([mb.false_deliveries(ev, v), np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns), mb.light_counts(ev, v)["timely_lead1"]])
        out[n] = mx5.interp_counts(xs, [f(v) for v in cu.values()], cs)
    return out


rows, pool = [], {p[2]: [] for p in PAIRS}
for c in COHORTS:
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    hr = np.bincount(si, minlength=ns) * 0.5 / 3600; fw = np.bincount(si, weights=ev.fog.astype(float), minlength=ns); ep = np.bincount(esi, minlength=ns).astype(float)
    S = [eq_counts(c, sd, ev, si, esi, ns) for sd in SEEDS]
    M = {n: np.mean([s[n] for s in S], axis=0) for n in S[0]}
    for x, o, lab in PAIRS:
        pool[lab].append((M[x], M[o], hr, fw, ep))
        per_seed = [s[x][0].sum() / s[o][0].sum() for s in S]
        rows.append((c, lab, M[x], M[o], hr, fw, ep, per_seed))
for lab, L in pool.items():
    x, o, hr, fw, ep = (np.concatenate([l[i] for l in L], axis=-1) for i in range(5))
    rows.append(("pooled, 6 cohorts", lab, x, o, hr, fw, ep, None))
rng = np.random.default_rng(2026); out = []
for c, lab, x, o, hr, fw, ep, ps in rows:
    n = x.shape[1]; B = [rng.integers(0, n, n) for _ in range(2000)]
    ratio = x[0].sum() / o[0].sum(); rb = [x[0][b].sum() / max(o[0][b].sum(), 1e-9) for b in B]
    fd = mb.invert(x[0] - o[0], hr, mc=mx5.N_INV); fg = mb.invert(x[1] - o[1], fw / 100, mc=mx5.N_INV); tl = mb.invert(x[2] - o[2], ep / 100, mc=mx5.N_INV)
    out.append({"cohort": c, "comparison": lab, "patients": n, "FD/h new": x[0].sum() / hr.sum(), "FD/h old": o[0].sum() / hr.sum(), "FD ratio": ratio,
                "ratio_lo": np.quantile(rb, .025), "ratio_hi": np.quantile(rb, .975), "ratio per seed": "" if ps is None else " ".join(f"{v:.2f}" for v in ps),
                "FD/h diff": fd[0], "fd_lo": fd[3], "fd_hi": fd[4], "FoG time diff pp": fg[0], "fg_lo": fg[3], "fg_hi": fg[4], "fg_p": fg[2],
                "timely diff pp": tl[0], "tl_lo": tl[3], "tl_hi": tl[4]})
R = pd.DataFrame(out); R.to_csv(os.path.join(OUTC, "learner_equal_cueon_5seeds.csv"), index=False)
pd.set_option("display.width", 280); print(R.round(2).to_string(index=False))
