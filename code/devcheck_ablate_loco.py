import os, sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "three"
import numpy as np, pandas as pd
import devcheck_chancecorr as cc
import devcheck_bca as bc
import devcheck_ablate_summary as s

OUT = os.path.join(s.ROOT, "results_devcheck", "loco"); os.makedirs(OUT, exist_ok=True)
SCOPES = (("three screened", ("tdcsfog", "daphnet", "multimodal")), ("without tdcsfog", ("daphnet", "multimodal")),
          ("without DAPHNET", ("tdcsfog", "multimodal")), ("without Multimodal", ("tdcsfog", "daphnet")),
          ("tdcsfog only", ("tdcsfog",)), ("DAPHNET only", ("daphnet",)), ("Multimodal only", ("multimodal",)))
KEEP = ("learner, 23 features (G23 - RF)", "feature step, total (all base + deterioration vs 23)", "base extension, without deterioration",
        "base extension, with deterioration", "deterioration, on 23 features", "deterioration, on all base features",
        "main effect, base extension (mean of both)", "main effect, deterioration (mean of both)", "interaction (base extension x deterioration)")

FIVE = ("tdcsfog", "defog", "daphnet", "multimodal", "fogstar")
LABS5 = ("D*", "HGB-D", "H", "A", "G23-D", "G23-A")
STEPS5 = (("learner, 23 features (G23 - RF)", {"23": 1, "rf": -1}), ("feature step, total (all base + deterioration vs 23)", {"base+det": 1, "23": -1}),
          ("learner and features (base + deterioration HGB vs RF)", {"base+det": 1, "rf": -1}))
SCOPES5 = (("five with reference", FIVE),) + tuple((f"five without {c}", tuple(x for x in FIVE if x != c)) for c in FIVE)


def per_cohort5():
    import mx_burden as mb, mx5_anticipation as mx5
    from devcheck_ctl import cohort_meta, full_ev, load_cues, OUTC
    M = {}
    for c in FIVE:
        meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev); S = []
        for sd in s.SEEDS:
            cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0]); o = {}
            for lab in LABS5:
                cu = {k[1]: v for k, v in load_cues(c, sd, s.CUE[lab][0]).items() if k[0] == "burden"}
                f = lambda v: np.stack([mb.false_deliveries(ev, v), np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns)])
                o[lab] = mx5.interp_counts([float(v.mean()) for v in cu.values()], [f(v) for v in cu.values()], cs)
            S.append(o)
        M[c] = {k: np.mean([x[k] for x in S], axis=0) for k in S[0]}
        M[c]["fogw"] = np.bincount(si, weights=ev.fog.astype(float), minlength=ns)
    return M


def above5(cl):
    T, _ = cc.terms(cl, "mean"); ex = {q: T[q + "obs"] - T[q + "null"] for q in ("D*", "HGB-D", "H", "A")}
    for lab in ("G23-D", "G23-A"):
        G = {}
        for c in cl:
            zs = [dict(np.load(os.path.join(s.G23, f"{c}_seed{sd}.npz"))) for sd in s.SEEDS]; e = zs[0]["esi"]; ns = len(zs[0]["hours"])
            for q in ("obs", "null"):
                G.setdefault(q, []).append(np.mean([np.bincount(e, weights=z[f"{lab}|{q}"], minlength=ns) for z in zs], axis=0))
            G.setdefault("ep", []).append(np.bincount(e, minlength=ns).astype(float))
        G = {k: np.concatenate(v) for k, v in G.items()}; keep = G["ep"] > 0
        assert np.array_equal(G["ep"][keep], T["ep"])
        ex[lab] = G["obs"][keep] - G["null"][keep]
    return ex, T["ep"] / 100


def five():
    M = per_cohort5(); rows = []; rng = np.random.default_rng(2026)
    for scope, cl in SCOPES5:
        ex, ep = above5(cl)
        fd = {k: np.concatenate([M[c][k][0] for c in cl]) for k in LABS5}; fog = {k: np.concatenate([M[c][k][1] for c in cl]) for k in LABS5}
        fw = np.concatenate([M[c]["fogw"] for c in cl]); n = len(fw); B = [rng.integers(0, n, n) for _ in range(2000)]
        for tgt, cells in s.CELLS.items():
            for lab, w in STEPS5:
                ratio = lambda b, w=w: float(np.exp(sum(wt * np.log(max(fd[cells[k]][b].sum(), 1e-9)) for k, wt in w.items())))
                r = bc.bca(ratio, B, n)
                g = cc.ci(sum(wt * fog[cells[k]] for k, wt in w.items()), fw / 100)
                t = cc.ci(sum(wt * ex[cells[k]] for k, wt in w.items()), ep)
                base = {"scope": scope, "cohorts": "+".join(cl), "target": "detection" if tgt == "D" else "pre-FoG", "step": lab}
                rows.append({**base, "measure": "false-delivery ratio (BCa)", "est": r[0], "lo": r[3], "hi": r[4], "participants": n})
                rows.append({**base, "measure": "FoG time under the cue, pp", "est": g[0], "lo": g[1], "hi": g[2], "p": g[3], "participants": n})
                rows.append({**base, "measure": "timely starts above chance, pp", "est": t[0], "lo": t[1], "hi": t[2], "p": t[3], "participants": len(ep)})
    R = pd.DataFrame(rows); R["seeds"] = "42+1+2+3+4"
    R.to_csv(os.path.join(OUT, "five_cohort_feature_steps_seeds5.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 60)
    print(R[["scope", "target", "step", "measure", "est", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__" and MODE == "five":
    five()
elif __name__ == "__main__":
    M = s.per_cohort(); rows = []; rng = np.random.default_rng(2026)
    for scope, cl in SCOPES:
        ex, ep = s.above(cl)
        fd = {k: np.concatenate([M[c][k][0] for c in cl]) for k in s.CUE}; fog = {k: np.concatenate([M[c][k][1] for c in cl]) for k in s.CUE}
        fw = np.concatenate([M[c]["fogw"] for c in cl]); n = len(fw); B = [rng.integers(0, n, n) for _ in range(2000)]
        for tgt, cells in s.CELLS.items():
            for lab, w in s.COMBOS:
                if lab not in KEEP:
                    continue
                ratio = lambda b, w=w: float(np.exp(sum(wt * np.log(max(fd[cells[k]][b].sum(), 1e-9)) for k, wt in w.items())))
                r = bc.bca(ratio, B, n)
                g = cc.ci(sum(wt * fog[cells[k]] for k, wt in w.items()), fw / 100)
                t = cc.ci(sum(wt * ex[cells[k]] for k, wt in w.items()), ep)
                base = {"scope": scope, "cohorts": "+".join(cl), "target": "detection" if tgt == "D" else "pre-FoG", "step": lab}
                rows.append({**base, "measure": "false-delivery ratio (BCa)", "est": r[0], "lo": r[3], "hi": r[4], "participants": n})
                rows.append({**base, "measure": "FoG time under the cue, pp", "est": g[0], "lo": g[1], "hi": g[2], "p": g[3], "participants": n})
                rows.append({**base, "measure": "timely starts above chance, pp", "est": t[0], "lo": t[1], "hi": t[2], "p": t[3], "participants": len(ep)})
    R = pd.DataFrame(rows); R["seeds"] = "42+1+2+3+4"
    R.to_csv(os.path.join(OUT, "loco_feature_ablation_seeds5.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 60)
    print(R[["scope", "target", "step", "measure", "est", "lo", "hi"]].round(3).to_string(index=False))
