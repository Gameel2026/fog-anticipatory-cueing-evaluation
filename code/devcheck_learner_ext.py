import os, sys
import numpy as np, pandas as pd
import devcheck_bca as bc
import devcheck_chancecorr as cc
from devcheck_ctl import ARGS, m3, m4, mx5, mb, A_, H_, HD, D_, OUTC, cohort_meta, full_ev, load_cues

SEEDS = bc.SEEDS
PAIRS = ((H_, A_, "H/A"), (HD, D_, "HGB-D/D*"))
NEW = ("daphnet", "multimodal", "fogstar", "defog")


def eq_counts_sub(c, seed, meta, idx):
    ev_full = full_ev(meta); y2 = meta["y2"].to_numpy()
    ev = m3.Ev(meta, y2, idx); si, esi, ns = mb._index(ev)
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    out = {}
    for nm in (A_, H_, HD, D_):
        cu = {k[1]: v for k, v in load_cues(c, seed, nm).items() if k[0] == "burden"}
        xs = [float(v.mean()) for v in cu.values()]
        f = lambda v: np.stack([mb.false_deliveries(ev, v[idx]), np.bincount(si, weights=(v[idx] & ev.fog).astype(float), minlength=ns),
                                np.bincount(si, minlength=ns).astype(float) * 0.5 / 3600, np.bincount(si, weights=ev.fog.astype(float), minlength=ns)])
        out[nm] = mx5.interp_counts(xs, [f(v) for v in cu.values()], cs)
    return out


def ratios(blocks, label, rows, rng):
    for x, o, lab in PAIRS:
        X = np.concatenate([b[x][0] for b in blocks]); O = np.concatenate([b[o][0] for b in blocks])
        n = len(X); B = [rng.integers(0, n, n) for _ in range(2000)]
        r = bc.bca(lambda bb, X=X, O=O: X[bb].sum() / max(O[bb].sum(), 1e-9), B, n)
        fw = np.concatenate([b[x][3] for b in blocks]); fx = np.concatenate([b[x][1] for b in blocks]); fo = np.concatenate([b[o][1] for b in blocks])
        g = cc.ci(fx - fo, fw / 100)
        hrs = np.concatenate([b[x][2] for b in blocks])
        rows.append({"scope": label, "quantity": lab, "participants": n, "ratio": r[0], "bca_lo": r[3], "bca_hi": r[4],
                     "FD/h x": X.sum() / hrs.sum(), "FD/h o": O.sum() / hrs.sum(),
                     "FoG time under cue % x": 100 * fx.sum() / fw.sum(), "FoG time under cue % o": 100 * fo.sum() / fw.sum(),
                     "FoG time difference pp": g[0], "fog_lo": g[1], "fog_hi": g[2]})


def seedmean(c, meta, idx):
    S = [eq_counts_sub(c, sd, meta, idx) for sd in SEEDS]
    return {k: np.mean([s[k] for s in S], axis=0) for k in S[0]}


def a2():
    rows, rng = [], np.random.default_rng(2026)
    M = {}
    for c in NEW:
        meta = cohort_meta(c); M[c] = seedmean(c, meta, np.arange(len(meta)))
    for c in NEW:
        ratios([M[c]], c, rows, rng)
    ratios([M[c] for c in NEW], "pooled: DAPHNET, Multimodal, FoG-STAR, defog", rows, rng)
    R = pd.DataFrame(rows)
    T, _ = cc.terms(("daphnet", "multimodal"), "mean"); ep = T["ep"] / 100
    ex = {s: T[s + "obs"] - T[s + "null"] for s in cc.NAMES.values()}
    tl = []
    for lab, d in (("H - A, chance-corrected", ex["H"] - ex["A"]), ("HGB-D - D*, chance-corrected", ex["HGB-D"] - ex["D*"]),
                   ("H - D*, chance-corrected", ex["H"] - ex["D*"]), ("H - HGB-D, chance-corrected", ex["H"] - ex["HGB-D"])):
        tl.append(cc.row("pooled: DAPHNET, Multimodal", "mean", lab, d, ep, {"participants": len(ep), "episodes": T["ep"].sum()}))
    TL = pd.DataFrame(tl)
    R.to_csv(os.path.join(OUTC, "learner_unused_cohorts_ratios.csv"), index=False)
    TL.to_csv(os.path.join(OUTC, "learner_unused_cohorts_timely.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False)); print(TL.round(3).to_string(index=False))


def a8():
    c = "defog"; meta = cohort_meta(c)
    mp = pd.read_csv(os.path.join(m4.KAGGLE, "daphnet_format", "kaggle_subject_mapping.csv"))
    mp = mp[mp.folder == "defog_back"]
    kind = {(int(s[1:3]), int(s[4:6])): k for s, k in zip(mp.S, mp.kind)}
    rec = np.array([kind[(a, b)] for a, b in zip(meta["subject"].to_numpy(), meta["run"].to_numpy())])
    rows, rng = [], np.random.default_rng(2026)
    for lab, m in (("all defog recordings", np.ones(len(meta), bool)), ("typed recordings only", rec == "defog")):
        idx = np.flatnonzero(m)
        Mx = seedmean(c, meta, idx)
        keep = Mx[A_][2] > 0
        Mx = {k: v[:, keep] for k, v in Mx.items()}
        ratios([Mx], lab, rows, rng)
        ev = m3.Ev(meta, meta["y2"].to_numpy(), idx)
        rows[-1]["episodes"] = rows[-2]["episodes"] = len(ev.es)
        rows[-1]["recordings"] = rows[-2]["recordings"] = int(pd.Series(list(zip(meta["subject"].to_numpy()[idx], meta["run"].to_numpy()[idx]))).nunique())
        rows[-1]["hours"] = rows[-2]["hours"] = len(idx) * 0.5 / 3600
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "defog_typed_labels_only.csv"), index=False)
    pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    {"a2": a2, "a8": a8}[ARGS[0]]()
