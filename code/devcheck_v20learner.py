import os, sys
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_bca as bc
P = os.path.join("results_devcheck", "patient_units"); T = os.path.join("results_devcheck", "newref", "twente", "patient_units"); S = (42, 1, 2, 3, 4)
SETS = {"original six": ("twente", "tdcsfog", "daphnet", "multimodal", "defog", "fogstar"), "without twente and tdcsfog": ("daphnet", "multimodal", "defog", "fogstar"), "without twente and tdcsfog, with two further": ("daphnet", "multimodal", "defog", "fogstar", "stanford", "abc")}; R = []
for l, cl in SETS.items():
    D = []
    for c in cl:
        z = [np.load(os.path.join(T if c == "twente" else P, f"{c}_seed{s}.npz")) for s in S]; D.append({k: np.mean([q[k] for q in z], axis=0) for k in z[0].files if k in ("hours", "fog") or k.startswith("equal|")})
    g = lambda k: np.concatenate([d[k] for d in D])
    for a, b in (("H", "A"), ("HGB-D", "D*")):
        x, y, u, v, fo = g(f"equal|{a}|fd"), g(f"equal|{b}|fd"), g(f"equal|{a}|fogon"), g(f"equal|{b}|fogon"), g("fog"); n = len(x); rng = np.random.default_rng(2026); B = [rng.integers(0, n, n) for _ in range(2000)]; r = bc.bca(lambda i: x[i].sum() / max(y[i].sum(), 1e-9), B, n); f = bc.bca(lambda i: 100 * (u[i] - v[i]).sum() / max(fo[i].sum(), 1e-9), B, n); R.append({"set": l, "contrast": f"{a}/{b}", "participants": n, "ratio": r[0], "lo": r[3], "hi": r[4], "fog pp": f[0], "fog lo": f[3], "fog hi": f[4]})
R = pd.DataFrame(R); os.makedirs("results_devcheck/v20", exist_ok=True); R.to_csv("results_devcheck/v20/learner_without_selection_cohorts.csv", index=False); print(R.round(2).to_string(index=False))
