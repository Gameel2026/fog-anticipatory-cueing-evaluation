import os
import numpy as np, pandas as pd
from devcheck_ctl import m3, mx5, mb, H_, D_, OUTC, cohort_meta, full_ev, load_cues

SEEDS = (42, 1, 2, 3, 4)
COH = ("tdcsfog", "defog")


def terms(c, seed, meta, ev, med, both):
    si, esi, ns = mb._index(ev)
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    ok = np.isin(ev.subjects, both)
    out = {}
    for n in (H_, D_):
        cu = {k[1]: v for k, v in load_cues(c, seed, n).items() if k[0] == "burden"}
        xs = [float(v.mean()) for v in cu.values()]
        for st in (0, 1):
            w = med == st; e = w[ev.es]
            def f(v):
                t = m3.timely_flags(ev, np.where(ev.back >= 0, v[np.maximum(ev.back, 0)], False))
                d = ev.deliveries(v, mb.GAP_W); rs = d & ~(np.r_[False, d[:-1]] & ~ev.first)
                rid = np.cumsum(rs) * d; nr = int(rs.sum())
                z = np.bincount(rid[d], weights=ev.zone[d].astype(float), minlength=nr + 1)[1:] == 0
                fs = np.zeros(ev.n, bool); fs[np.flatnonzero(rs)[z]] = True
                return np.stack([np.bincount(esi, weights=(t & e).astype(float), minlength=ns), np.bincount(esi, weights=e.astype(float), minlength=ns),
                                 np.bincount(si, weights=(fs & w).astype(float), minlength=ns), np.bincount(si, weights=w.astype(float), minlength=ns) * 0.5 / 3600,
                                 np.bincount(si, weights=(v & w & ev.fog).astype(float), minlength=ns), np.bincount(si, weights=(w & ev.fog).astype(float), minlength=ns),
                                 np.bincount(si, weights=(v & w).astype(float), minlength=ns), np.bincount(si, weights=w.astype(float), minlength=ns)])[:, ok]
            out[(n, st)] = mx5.interp_counts(xs, [f(v) for v in cu.values()], cs)
    return out


def contrast(a, b):
    tl = mb.invert(a[0] - b[0], a[1] / 100, mc=mx5.N_INV)
    fd = mb.invert(a[2] - b[2], a[3], mc=mx5.N_INV)
    fg = mb.invert(a[4] - b[4], a[5] / 100, mc=mx5.N_INV)
    lv = lambda x: (100 * x[0].sum() / x[1].sum(), x[2].sum() / x[3].sum(), 100 * x[4].sum() / x[5].sum(), 100 * x[6].sum() / x[7].sum())
    return tl, fd, fg, lv(a), lv(b)


rows, pooled = [], {}
for c in COH:
    meta = cohort_meta(c); ev = full_ev(meta); med = meta["med"].to_numpy()
    both = [s for s in ev.subjects if {0, 1} <= set(med[ev.subj == s])]
    T = {sd: terms(c, sd, meta, ev, med, both) for sd in SEEDS}
    for sd in list(SEEDS) + ["mean of 5 seeds"]:
        for st, nm in ((0, "OFF"), (1, "ON")):
            if sd == "mean of 5 seeds":
                a, b = (np.mean([T[s][(n, st)] for s in SEEDS], axis=0) for n in (H_, D_))
                pooled.setdefault(nm, []).append((a, b))
            else:
                a, b = T[sd][(H_, st)], T[sd][(D_, st)]
            tl, fd, fg, la, lb = contrast(a, b)
            rows.append({"cohort": c, "seed": sd, "state": nm, "patients": len(both), "episodes": int(a[1].sum()), "H timely %": la[0], "D* timely %": lb[0],
                         "H - D* timely pp": tl[0], "lo": tl[3], "hi": tl[4], "p": tl[2], "H - D* FD/h": fd[0], "fd_lo": fd[3], "fd_hi": fd[4],
                         "H - D* FoG time pp": fg[0], "fg_lo": fg[3], "fg_hi": fg[4], "H cue-on %": la[3], "D* cue-on %": lb[3]})
for nm, L in pooled.items():
    a, b = (np.concatenate([x[i] for x in L], axis=1) for i in (0, 1))
    tl, fd, fg, la, lb = contrast(a, b)
    rows.append({"cohort": "tdcsfog + defog", "seed": "mean of 5 seeds", "state": nm, "patients": a.shape[1], "episodes": int(a[1].sum()), "H timely %": la[0], "D* timely %": lb[0],
                 "H - D* timely pp": tl[0], "lo": tl[3], "hi": tl[4], "p": tl[2], "H - D* FD/h": fd[0], "fd_lo": fd[3], "fd_hi": fd[4],
                 "H - D* FoG time pp": fg[0], "fg_lo": fg[3], "fg_hi": fg[4], "H cue-on %": la[3], "D* cue-on %": lb[3]})
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "on_off_main_claim.csv"), index=False)
pd.set_option("display.width", 260); print(R.round(2).to_string(index=False))
