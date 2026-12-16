import os
import numpy as np, pandas as pd
from devcheck_ctl import mx5, mb, H_, D_, OUTC, cohort_meta, full_ev, load_cues

SEEDS = (42, 1, 2, 3, 4)
COH = ("twente", "tdcsfog", "daphnet", "multimodal")
ZN = [f"pre {p / 2:g} s, post {q / 2:g} s" for p, q in mx5.ZONES]


def cohort_terms(c):
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    hrs = np.bincount(si, minlength=ns) * 0.5 / 3600; ep = np.bincount(esi, minlength=ns).astype(float)
    zones = [mx5.zone_of(ev, p, q) for p, q in mx5.ZONES]
    out = {}
    for sd in SEEDS:
        cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
        cues = {n: load_cues(c, sd, n) for n in (H_, D_)}
        cnt = {}
        for n, cu in cues.items():
            for k, v in cu.items():
                cnt[(n, k)] = (mb.light_counts(ev, v)["timely_lead1"], [mb.false_deliveries(ev, v, z) for z in zones], float(v.mean()))
        eq = {}
        for n in (H_, D_):
            ks = [k for k in cues[n] if k[0] == "burden"]
            xs = [cnt[(n, k)][2] for k in ks]
            eq[n] = (mx5.interp_counts(xs, [cnt[(n, k)][0] for k in ks], cs), [mx5.interp_counts(xs, [cnt[(n, k)][1][z] for k in ks], cs) for z in range(len(zones))])
        mf = []
        for z in range(len(zones)):
            fk = {n: [k for k in cues[n] if k[0] == "frontier"] for n in (H_, D_)}
            xs = {n: [cnt[(n, k)][1][z].sum() / hrs.sum() for k in fk[n]] for n in (H_, D_)}
            lo, hi = max(min(v) for v in xs.values()), min(max(v) for v in xs.values())
            g = np.linspace(lo, hi, 21) if hi > lo else np.array([lo])
            m = {n: (np.mean([mx5.interp_counts(xs[n], [cnt[(n, k)][0] for k in fk[n]], x) for x in g], axis=0),
                     np.mean([mx5.interp_counts(xs[n], [cnt[(n, k)][1][z] for k in fk[n]], x) for x in g], axis=0)) for n in (H_, D_)}
            mf.append((m, (lo, hi)))
        out[sd] = (eq, mf)
    return ep, hrs, out


def inv(d, den):
    r = mb.invert(d, den, mc=mx5.N_INV)
    return r[0], r[3], r[4], r[2]


T = {c: cohort_terms(c) for c in COH}
EP = np.concatenate([T[c][0] for c in COH]); HR = np.concatenate([T[c][1] for c in COH])
rows = []
for sd in list(SEEDS) + ["mean of 5 seeds"]:
    pick = (lambda c: [T[c][2][s] for s in SEEDS]) if sd == "mean of 5 seeds" else (lambda c, sd=sd: [T[c][2][sd]])
    def cat(f):
        return np.concatenate([np.mean([f(x) for x in pick(c)], axis=0) for c in COH])
    tl = inv(cat(lambda x: x[0][H_][0] - x[0][D_][0]), EP / 100)
    for z, zn in enumerate(ZN):
        fd = inv(cat(lambda x: x[0][H_][1][z] - x[0][D_][1][z]), HR)
        mt = inv(cat(lambda x: x[1][z][0][H_][0] - x[1][z][0][D_][0]), EP / 100)
        mfd = inv(cat(lambda x: x[1][z][0][H_][1] - x[1][z][0][D_][1]), HR)
        sup = "; ".join(f"{c} {np.mean([x[1][z][1][0] for x in pick(c)]):.0f}-{np.mean([x[1][z][1][1] for x in pick(c)]):.0f}" for c in COH)
        rows.append({"seed": sd, "zone": zn, "equal cue-on: H - D* timely pp": tl[0], "tl_lo": tl[1], "tl_hi": tl[2], "tl_p": tl[3],
                     "equal cue-on: H - D* FD/h": fd[0], "fd_lo": fd[1], "fd_hi": fd[2], "fd_p": fd[3],
                     "matched FD: H - D* timely pp": mt[0], "mt_lo": mt[1], "mt_hi": mt[2], "mt_p": mt[3],
                     "matched FD: H - D* FD/h": mfd[0], "matched FD support (FD/h)": sup})
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "tolerance_zone_main_claim.csv"), index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 80)
print(R.drop(columns=["matched FD support (FD/h)"]).round(3).to_string(index=False))
print(R[R.seed == "mean of 5 seeds"][["zone", "matched FD support (FD/h)"]].to_string(index=False))
