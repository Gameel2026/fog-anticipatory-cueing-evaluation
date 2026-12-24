import os
import numpy as np, pandas as pd
import devcheck_bca as bc
import sys; sys.argv = ["x", "none"]
import devcheck_cascade3 as k3
PU = "results_devcheck/patient_units"; S = (42, 1, 2, 3, 4)
SETS = [("three laboratory", ("tdcsfog", "daphnet", "multimodal")), ("home (defog)", ("defog",)), ("fogstar", ("fogstar",)), ("original five", k3.ORIG), ("two further", k3.NEW), ("seven", k3.COH)]
C = {"RF: A - D*": {"A": 1, "D*": -1}, "GB: H - HGB-D": {"H": 1, "HGB-D": -1}, "target, mean of both learners": {"A": .5, "H": .5, "D*": -.5, "HGB-D": -.5}, "learner, mean of both targets": {"H": .5, "HGB-D": .5, "A": -.5, "D*": -.5}}
Z0 = {c: [np.load(f"{PU}/{c}_seed{s}.npz") for s in S] for c in k3.COH}; rows = []
for lab, cl in SETS:
    Z = {q: np.concatenate([np.mean([z[q] for z in Z0[c]], axis=0) for c in cl]) for q in Z0[cl[0]][0].files}; n = len(Z["ep"]); rng = np.random.default_rng(2026); B = [rng.integers(0, n, n) for _ in range(2000)]
    for l, w in C.items():
        g = lambda q: sum(v * Z[f"equal|{k}|{q}"] for k, v in w.items()); r = {"set": lab, "contrast": l}
        for name, num, den, m in (("unnecessary cues/h", g("fd"), Z["hours"], 1), ("FoG time pp", g("fogon"), Z["fog"], 100), ("timely above chance pp", g("obs") - g("null"), Z["ep"], 100)):
            x = bc.bca(lambda b: m * num[b].sum() / max(den[b].sum(), 1e-9), B, n); r[name] = f"{x[0]:.1f} [{x[3]:.1f}, {x[4]:.1f}]"
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv(os.path.join(k3.OUT, "target_contrast_equal_cueon.csv"), index=False); pd.set_option("display.width", 220); print(T.to_string(index=False))
per, use, _, _ = k3.load(); R = []
def stages(cl, w):
    out = {}
    for st, a, q, nq in k3.STAGES:
        out[st] = sum(v * k3.term(per, cl, k, a, q, nq) for k, v in w.items())
    out["decrease"] = out["single cue runs"] - out["chance subtracted"]; return out
W = {"H - D*": {"H": 1, "D*": -1}, "pre-FoG - detection target": C["target, mean of both learners"], "H": {"H": 1}}
for lab, cl in [("original five", k3.ORIG), ("two further", k3.NEW), ("seven", k3.COH)] + [(f"five without {c}", tuple(x for x in k3.ORIG if x != c)) for c in k3.ORIG]:
    E = np.concatenate([per[c]["ep"] for c in cl])
    for l, w in W.items():
        for st, x in stages(cl, w).items():
            e, lo, hi = k3.boot(x, E); R.append({"set": lab, "quantity": l, "stage": st, "v": f"{e:.1f} [{lo:.1f}, {hi:.1f}]"})
R = pd.DataFrame(R); R.to_csv(os.path.join(k3.OUT, "cascade_target_loco.csv"), index=False); print(R.set_index(["quantity", "set", "stage"]).v.unstack()[[s[0] for s in k3.STAGES] + ["decrease"]].to_string())
