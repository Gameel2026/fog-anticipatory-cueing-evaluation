import os
import numpy as np, pandas as pd
from devcheck_ctl import mx5, mb, A_, H_, HD, D_, OUTC, COHORTS, cohort_meta, full_ev, load_cues

SEEDS = (42, 1, 2, 3, 4)
POOL = ("twente", "tdcsfog", "daphnet", "multimodal")
CON = {"H - D*": (H_, D_), "H - A": (H_, A_), "HGB-D - D*": (HD, D_)}


def eq_counts(c, seed, ev, si, esi, ns):
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    out = {}
    for n in (A_, H_, HD, D_):
        cu = {k[1]: v for k, v in load_cues(c, seed, n).items() if k[0] == "burden"}
        xs = [float(v.mean()) for v in cu.values()]
        f = lambda v: np.stack([mb.light_counts(ev, v)["timely_lead1"], mb.false_deliveries(ev, v), np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns)])
        out[n] = mx5.interp_counts(xs, [f(v) for v in cu.values()], cs)
    return out


def est(x, o, den, B=None):
    d = x - o
    r = mb.invert(d, den, mc=mx5.N_INV)
    return r[0], r[3], r[4], r[2]


rows, keep = [], {}
for c in COHORTS:
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    ep = np.bincount(esi, minlength=ns).astype(float); hr = np.bincount(si, minlength=ns) * 0.5 / 3600; fw = np.bincount(si, weights=ev.fog.astype(float), minlength=ns)
    S = {sd: eq_counts(c, sd, ev, si, esi, ns) for sd in SEEDS}
    S["mean"] = {n: np.mean([S[sd][n] for sd in SEEDS], axis=0) for n in (A_, H_, HD, D_)}
    keep[c] = (S, ep, hr, fw)
    for sd, T in S.items():
        for lab, (x, o) in CON.items():
            t = est(T[x][0], T[o][0], ep / 100); f = est(T[x][1], T[o][1], hr); g = est(T[x][2], T[o][2], fw / 100)
            rows.append({"cohort": c, "seed": sd, "contrast": lab, "timely pp": t[0], "t_lo": t[1], "t_hi": t[2], "t_p": t[3], "FD/h": f[0], "f_lo": f[1], "f_hi": f[2],
                         "FoG time pp": g[0], "g_lo": g[1], "g_hi": g[2], "g_p": g[3], "FD ratio": T[x][1].sum() / T[o][1].sum(),
                         "x timely %": 100 * T[x][0].sum() / ep.sum(), "o timely %": 100 * T[o][0].sum() / ep.sum(), "x FD/h": T[x][1].sum() / hr.sum(), "o FD/h": T[o][1].sum() / hr.sum(),
                         "x FoG time %": 100 * T[x][2].sum() / fw.sum(), "o FoG time %": 100 * T[o][2].sum() / fw.sum()})
for sd in list(SEEDS) + ["mean"]:
    for lab, (x, o) in CON.items():
        cat = lambda i, n: np.concatenate([keep[c][0][sd][n][i] for c in POOL])
        ep, hr, fw = (np.concatenate([keep[c][j] for c in POOL]) for j in (1, 2, 3))
        t = est(cat(0, x), cat(0, o), ep / 100); f = est(cat(1, x), cat(1, o), hr); g = est(cat(2, x), cat(2, o), fw / 100)
        rows.append({"cohort": "pooled (Twente, tdcsfog, DAPHNET, Multimodal)", "seed": sd, "contrast": lab, "timely pp": t[0], "t_lo": t[1], "t_hi": t[2], "t_p": t[3],
                     "FD/h": f[0], "f_lo": f[1], "f_hi": f[2], "FoG time pp": g[0], "g_lo": g[1], "g_hi": g[2], "g_p": g[3], "FD ratio": cat(1, x).sum() / cat(1, o).sum(),
                     "x timely %": 100 * cat(0, x).sum() / ep.sum(), "o timely %": 100 * cat(0, o).sum() / ep.sum(), "x FD/h": cat(1, x).sum() / hr.sum(), "o FD/h": cat(1, o).sum() / hr.sum(),
                     "x FoG time %": 100 * cat(2, x).sum() / fw.sum(), "o FoG time %": 100 * cat(2, o).sum() / fw.sum()})
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "equal_cueon_by_cohort_seed.csv"), index=False)
pd.set_option("display.width", 250); print(R[R.seed == "mean"].round(2).to_string(index=False))
