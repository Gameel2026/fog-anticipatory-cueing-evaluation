import os
import numpy as np, pandas as pd
import mx_burden as mb
import mx5_anticipation as mx5
import devcheck_chancecorr as cc
import devcheck_bca as bc
from devcheck_ctl import cohort_meta, full_ev, load_cues, OUTC, A_, H_, HD, D_
import devcheck_ablate as ab

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS = bc.SEEDS; COHS = ("tdcsfog", "daphnet", "multimodal")
G23 = os.path.join(ROOT, "results_devcheck", "g23", "chancecorr")
CUE = {"D*": (D_, None), "HGB-D": (HD, None), "H": (H_, None), "A": (A_, None),
       "G23-D": ("G23 detection model", G23), "G23-A": ("G23 anticipation model", G23)}
for k in ("GB", "GB23D"):
    for nm, lab in zip(ab.names(k), ab.LABEL[k]):
        CUE[lab] = (nm, os.path.join(ab.OUTB, "chancecorr", k))
CELLS = {"D": {"23": "G23-D", "base": "GB-base-D", "23+det": "GB-23det-D", "base+det": "HGB-D", "rf": "D*"},
         "A": {"23": "G23-A", "base": "GB-base-A", "23+det": "GB-23det-A", "base+det": "H", "rf": "A"}}
SCOPES = (("pooled 3 (tdcsfog, DAPHNET, Multimodal)", COHS), ("DAPHNET + Multimodal", ("daphnet", "multimodal")))
COMBOS = [("learner, 23 features (G23 - RF)", {"23": 1, "rf": -1}),
          ("feature step, total (all base + deterioration vs 23)", {"base+det": 1, "23": -1}),
          ("base extension, without deterioration", {"base": 1, "23": -1}),
          ("base extension, with deterioration", {"base+det": 1, "23+det": -1}),
          ("deterioration, on 23 features", {"23+det": 1, "23": -1}),
          ("deterioration, on all base features", {"base+det": 1, "base": -1}),
          ("main effect, base extension (mean of both)", {"base": .5, "23": -.5, "base+det": .5, "23+det": -.5}),
          ("main effect, deterioration (mean of both)", {"23+det": .5, "23": -.5, "base+det": .5, "base": -.5}),
          ("interaction (base extension x deterioration)", {"base+det": 1, "23+det": -1, "base": -1, "23": 1})]


def per_cohort():
    M = {}
    for c in COHS:
        meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev); S = []
        for sd in SEEDS:
            cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0]); o = {}
            for lab, (nm, _) in CUE.items():
                cu = {k[1]: v for k, v in load_cues(c, sd, nm).items() if k[0] == "burden"}
                f = lambda v: np.stack([mb.false_deliveries(ev, v), np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns)])
                o[lab] = mx5.interp_counts([float(v.mean()) for v in cu.values()], [f(v) for v in cu.values()], cs)
            S.append(o)
        M[c] = {k: np.mean([x[k] for x in S], axis=0) for k in S[0]}
        M[c]["fogw"] = np.bincount(si, weights=ev.fog.astype(float), minlength=ns); M[c]["hours"] = np.bincount(si, minlength=ns) * 0.5 / 3600
    return M


def above(cl):
    T, _ = cc.terms(cl, "mean"); ex = {s: T[s + "obs"] - T[s + "null"] for s in ("D*", "HGB-D", "H", "A")}
    for lab, (_, d) in CUE.items():
        if d is None:
            continue
        G = {}
        for c in cl:
            zs = [dict(np.load(os.path.join(d, f"{c}_seed{s}.npz"))) for s in SEEDS]; e = zs[0]["esi"]; ns = len(zs[0]["hours"])
            for q in ("obs", "null"):
                G.setdefault(q, []).append(np.mean([np.bincount(e, weights=z[f"{lab}|{q}"], minlength=ns) for z in zs], axis=0))
            G.setdefault("ep", []).append(np.bincount(e, minlength=ns).astype(float))
        G = {k: np.concatenate(v) for k, v in G.items()}; keep = G["ep"] > 0
        assert np.array_equal(G["ep"][keep], T["ep"])
        ex[lab] = G["obs"][keep] - G["null"][keep]
    return ex, T["ep"] / 100


if __name__ == "__main__":
    M = per_cohort(); rows = []; rng = np.random.default_rng(2026)
    for scope, cl in SCOPES:
        ex, ep = above(cl)
        fd = {k: np.concatenate([M[c][k][0] for c in cl]) for k in CUE}; fog = {k: np.concatenate([M[c][k][1] for c in cl]) for k in CUE}
        fw = np.concatenate([M[c]["fogw"] for c in cl]); hrs = np.concatenate([M[c]["hours"] for c in cl]); n = len(fw); B = [rng.integers(0, n, n) for _ in range(2000)]
        for tgt, cells in CELLS.items():
            for lab, w in COMBOS:
                ratio = lambda b, w=w: float(np.exp(sum(wt * np.log(max(fd[cells[k]][b].sum(), 1e-9)) for k, wt in w.items())))
                r = bc.bca(ratio, B, n)
                g = cc.ci(sum(wt * fog[cells[k]] for k, wt in w.items()), fw / 100)
                t = cc.ci(sum(wt * ex[cells[k]] for k, wt in w.items()), ep)
                base = {"scope": scope, "target": "detection" if tgt == "D" else "pre-FoG", "step": lab, "cells": " ".join(f"{wt:+g}*{cells[k]}" for k, wt in w.items())}
                rows.append({**base, "measure": "false-delivery ratio (BCa)", "est": r[0], "lo": r[3], "hi": r[4], "participants": n})
                rows.append({**base, "measure": "FoG time under the cue, pp", "est": g[0], "lo": g[1], "hi": g[2], "p": g[3], "participants": n})
                rows.append({**base, "measure": "timely starts above chance, pp", "est": t[0], "lo": t[1], "hi": t[2], "p": t[3], "participants": len(ep)})
        for k, cells in CELLS.items():
            for c, lab in cells.items():
                rows.append({"scope": scope, "target": "detection" if k == "D" else "pre-FoG", "step": f"level: {c}", "cells": lab, "measure": "levels",
                             "FD per h": fd[lab].sum() / hrs.sum(), "FoG time %": 100 * fog[lab].sum() / fw.sum(), "above chance %": 100 * ex[lab].sum() / ep.sum() / 100})
    R = pd.DataFrame(rows); R["seeds"] = "42+1+2+3+4"
    R.to_csv(os.path.join(OUTC, "feature_ablation_2x2_stage1.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 60)
    print(R[R.measure != "levels"][["scope", "target", "step", "measure", "est", "lo", "hi"]].round(3).to_string(index=False))
