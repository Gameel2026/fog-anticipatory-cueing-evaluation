import os, sys
import numpy as np, pandas as pd
import devcheck_bca as bc
import devcheck_chancecorr as cc
from devcheck_ctl import mx5, mb, A_, H_, HD, D_, OUTC, cohort_meta, full_ev, load_cues

SEEDS = bc.SEEDS
COHS = ("twente", "tdcsfog", "defog", "fogstar", "multimodal", "daphnet")
CT = {D_: "D*", HD: "HGB-D", H_: "H", A_: "A"}
GRID = np.round(np.arange(0.05, 0.505, 0.025), 4)
PAIRS = (("HGB-D", "D*"), ("H", "A"))


def curves(c):
    meta = cohort_meta(c); ev = full_ev(meta); si, _, ns = mb._index(ev); out = {}
    hours = np.bincount(si, minlength=ns).astype(float) * 0.5 / 3600; fogw = np.bincount(si, weights=ev.fog.astype(float), minlength=ns)
    for sd in SEEDS:
        for nm, s in CT.items():
            cu = {k[1]: v for k, v in load_cues(c, sd, nm).items() if k[0] == "burden"}
            xs = np.array([float(v.mean()) for v in cu.values()])
            ys = [np.stack([mb.false_deliveries(ev, v), np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns)]) for v in cu.values()]
            out[(sd, s)] = (xs, ys)
    return out, hours, fogw


def main():
    rng = np.random.default_rng(2026); rows = []; blocks = {}
    for c in COHS:
        C, hours, fogw = curves(c)
        for g in GRID:
            ok = all(C[(sd, s)][0].min() <= g <= C[(sd, s)][0].max() for sd in SEEDS for s in CT.values())
            if ok:
                M = {s: np.mean([mx5.interp_counts(*C[(sd, s)], g) for sd in SEEDS], axis=0) for s in CT.values()}
                blocks.setdefault(g, []).append((c, M, hours, fogw))
        print(c, "done", flush=True)
    for g, bl in blocks.items():
        for scope, sel in (("pooled", [b for b in bl]), *[(b[0], [b]) for b in bl]):
            for x, o in PAIRS:
                X = np.concatenate([b[1][x][0] for b in sel]); O = np.concatenate([b[1][o][0] for b in sel]); n = len(X)
                fx = np.concatenate([b[1][x][1] for b in sel]); fo = np.concatenate([b[1][o][1] for b in sel]); fw = np.concatenate([b[3] for b in sel]); h = np.concatenate([b[2] for b in sel])
                r = (X.sum() / max(O.sum(), 1e-9), np.nan, np.nan); f = (100 * (fx.sum() - fo.sum()) / fw.sum(), np.nan, np.nan)
                if scope == "pooled":
                    B = [rng.integers(0, n, n) for _ in range(2000)]; q = bc.bca(lambda bb, X=X, O=O: X[bb].sum() / max(O[bb].sum(), 1e-9), B, n); r = (q[0], q[3], q[4])
                    f = cc.ci(fx - fo, fw / 100)
                rows.append({"realised cue-on %": 100 * g, "scope": scope, "cohorts": ",".join(b[0] for b in sel), "participants": n, "contrast": f"{x}/{o}",
                             "FD ratio": r[0], "bca_lo": r[1], "bca_hi": r[2], "FD/h x": X.sum() / h.sum(), "FD/h o": O.sum() / h.sum(),
                             "FoG time % x": 100 * fx.sum() / fw.sum(), "FoG time % o": 100 * fo.sum() / fw.sum(), "FoG diff pp": f[0], "fog_lo": f[1], "fog_hi": f[2]})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "learner_by_cueon_grid.csv"), index=False)
    P = R[R.scope == "pooled"]
    print(P[["realised cue-on %", "cohorts", "participants", "contrast", "FD ratio", "bca_lo", "bca_hi", "FoG diff pp", "fog_lo", "fog_hi"]].round(3).to_string())
    C = R[R.scope != "pooled"]
    print("per cohort: FD ratio max", C.groupby("contrast")["FD ratio"].max().round(3).to_dict(), "FoG diff min", C.groupby("contrast")["FoG diff pp"].min().round(2).to_dict())
    print(C.loc[C["FD ratio"] >= 1, ["realised cue-on %", "scope", "contrast", "FD ratio"]].to_string())
    print(C.loc[C["FoG diff pp"] <= 0, ["realised cue-on %", "scope", "contrast", "FoG diff pp"]].to_string())


if __name__ == "__main__":
    main()
