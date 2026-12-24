import os
import numpy as np, pandas as pd
import devcheck_bca as bc
import devcheck_chancecorr as cc
import devcheck_frontier as fr
from devcheck_ctl import mx5, mb, A_, H_, HD, D_, OUTC, cohort_meta, full_ev, load_cues
from devcheck_episodes import weights

SEEDS = bc.SEEDS
COHS = ("twente", "tdcsfog", "defog", "fogstar", "multimodal", "daphnet")
SS = "Start-sustain"
CT = {D_: "D*", HD: "HGB-D", H_: "H", A_: "A", SS: SS, "Selected hybrid": "Selected hybrid", "Fusion (mean or max)": "Fusion", "H with off-delay": "H with off-delay"}
PAIRS = (("Start-sustain", "HGB-D"), ("Start-sustain", "H"), ("Start-sustain", "D*"), ("H", "A"), ("HGB-D", "D*"))


def eq_counts(c, seed, ev, si, ns):
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    out = {}
    for nm, s in CT.items():
        cu = {k[1]: v for k, v in load_cues(c, seed, nm).items() if k[0] == "burden"}
        xs = [float(v.mean()) for v in cu.values()]
        f = lambda v: np.stack([mb.false_deliveries(ev, v), np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns),
                                np.bincount(si, minlength=ns).astype(float) * 0.5 / 3600, np.bincount(si, weights=ev.fog.astype(float), minlength=ns),
                                np.bincount(si, weights=v.astype(float), minlength=ns)])
        out[s] = mx5.interp_counts(xs, [f(v) for v in cu.values()], cs)
    return out


def ratio_rows(blocks, label, rng):
    rows = []
    for x, o in PAIRS:
        X = np.concatenate([b[x][0] for b in blocks]); O = np.concatenate([b[o][0] for b in blocks]); n = len(X)
        B = [rng.integers(0, n, n) for _ in range(2000)]
        r = bc.bca(lambda bb, X=X, O=O: X[bb].sum() / max(O[bb].sum(), 1e-9), B, n)
        fw = np.concatenate([b[x][3] for b in blocks]); fx = np.concatenate([b[x][1] for b in blocks]); fo = np.concatenate([b[o][1] for b in blocks])
        g = cc.ci(fx - fo, fw / 100); h = np.concatenate([b[x][2] for b in blocks])
        rows.append({"scope": label, "quantity": f"{x}/{o}", "participants": n, "ratio": r[0], "bca_lo": r[3], "bca_hi": r[4],
                     "FD/h x": X.sum() / h.sum(), "FD/h o": O.sum() / h.sum(),
                     "cue-on % x": 100 * np.concatenate([b[x][4] for b in blocks]).sum() / (h.sum() * 7200), "cue-on % o": 100 * np.concatenate([b[o][4] for b in blocks]).sum() / (h.sum() * 7200),
                     "FoG time % x": 100 * fx.sum() / fw.sum(), "FoG time % o": 100 * fo.sum() / fw.sum(), "FoG time difference pp": g[0], "fog_lo": g[1], "fog_hi": g[2]})
    return rows


def eq_timely():
    T = {}
    for c in fr.COH3:
        acc = {}
        for sd in SEEDS:
            z = np.load(os.path.join(fr.OUT, f"{c}_seed{sd}.npz")); e = z["esi"]; ns = len(z["hours"])
            cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
            win = z["hours"].sum() * 7200
            for s in CT.values():
                xs = [z[f"{s}|{k}|cueon"].sum() / win for k in fr.KEYS]; i, j, w = weights(xs, cs)
                for q in ("obs", "null"):
                    v = (1 - w) * z[f"{s}|{fr.KEYS[i]}|{q}"] + w * z[f"{s}|{fr.KEYS[j]}|{q}"]
                    acc.setdefault(s + q, []).append(np.bincount(e, weights=v, minlength=ns))
        for k, v in acc.items():
            T.setdefault(k, []).append(np.mean(v, axis=0))
        T.setdefault("ep", []).append(np.bincount(e, minlength=ns).astype(float))
    T = {k: np.concatenate(v) for k, v in T.items()}; keep = T["ep"] > 0
    T = {k: v[keep] for k, v in T.items()}; ep = T["ep"] / 100
    C, _ = cc.terms(fr.COH3, "mean")
    rows = []
    for s in ("D*", "HGB-D", "H", "A"):
        rows.append({"quantity": f"check {s}", "est": 100 * (T[s + "obs"] - T[s + "null"]).sum() / T["ep"].sum(), "saved": 100 * (C[s + "obs"] - C[s + "null"]).sum() / C["ep"].sum(),
                     "obs equal": bool(np.allclose(T[s + "obs"], C[s + "obs"]))})
    ex = {s: T[s + "obs"] - T[s + "null"] for s in CT.values()}
    for s in CT.values():
        rows.append({"quantity": f"{s} above chance %", "est": 100 * ex[s].sum() / T["ep"].sum(), "timely %": 100 * T[s + "obs"].sum() / T["ep"].sum(), "chance %": 100 * T[s + "null"].sum() / T["ep"].sum()})
    for x, o in (("Start-sustain", "H"), ("Start-sustain", "HGB-D"), ("Start-sustain", "D*"), ("Selected hybrid", "H"), ("Fusion", "H"), ("H with off-delay", "H"), ("H", "HGB-D"), ("H", "D*"), ("HGB-D", "D*")):
        r = cc.ci(ex[x] - ex[o], ep); rows.append({"quantity": f"{x} - {o}, chance-corrected", "est": r[0], "lo": r[1], "hi": r[2], "p": r[3], "participants": len(ep)})
    return pd.DataFrame(rows)


def frontier_mean(names=("D*", "HGB-D", "A", "H", "Start-sustain"), n=101):
    P = {s: fr.load_set(s, list(SEEDS), fr.COH3) for s in names}
    h = sum(p["hours"].sum() for p in P[names[0]])
    xs = {s: [sum(p[k]["fd"].sum() for p in P[s]) / h for k in fr.KEYS] for s in names}
    lo, hi = max(min(v) for v in xs.values()), min(max(v) for v in xs.values()); grid = np.linspace(lo, hi, n)
    ep = np.concatenate([p["ep"] for p in P[names[0]]]); keep = ep > 0; fw = np.concatenate([p["fogw"] for p in P[names[0]]]).sum()
    M, F = {}, {}
    for s in names:
        cnt = [np.concatenate([p[k]["obs"] - p[k]["null"] for p in P[s]]) for k in fr.KEYS]
        fog = [np.concatenate([p[k]["fog"] for p in P[s]]) for k in fr.KEYS]
        M[s] = np.mean([mx5.interp_counts(xs[s], cnt, x) for x in grid], axis=0); F[s] = np.mean([mx5.interp_counts(xs[s], fog, x) for x in grid], axis=0)
    rows = [{"quantity": f"{s} mean above chance %", "est": 100 * M[s][keep].sum() / ep[keep].sum(), "FoG time %": 100 * F[s].sum() / fw, "FD/h from": lo, "FD/h to": hi} for s in names]
    for x, o in (("Start-sustain", "H"), ("Start-sustain", "HGB-D"), ("H", "HGB-D"), ("HGB-D", "D*"), ("H", "A"), ("H", "D*")):
        r = cc.ci((M[x] - M[o])[keep], ep[keep] / 100)
        rows.append({"quantity": f"{x} - {o}", "est": r[0], "lo": r[1], "hi": r[2], "p": r[3], "FD/h from": lo, "FD/h to": hi, "participants": int(keep.sum())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    M = {}
    for c in COHS:
        meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
        S = [eq_counts(c, sd, ev, si, ns) for sd in SEEDS]; M[c] = {k: np.mean([s[k] for s in S], axis=0) for k in S[0]}
        print(c, "done", flush=True)
    rng = np.random.default_rng(2026); rows = []
    for c in COHS:
        rows += ratio_rows([M[c]], c, rng)
    rows += ratio_rows([M[c] for c in COHS], "pooled, 6 cohorts", rng)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "start_sustain_ratios.csv"), index=False)
    E = eq_timely(); E.to_csv(os.path.join(OUTC, "start_sustain_equal_cueon_pooled3.csv"), index=False)
    A = frontier_mean(); A.to_csv(os.path.join(OUTC, "frontier_mean_above_chance_pooled3.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(R.round(3).to_string(index=False)); print(E.round(3).to_string(index=False)); print(A.round(3).to_string(index=False))
