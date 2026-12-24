import os, sys
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_pardoel as dp
import devcheck_pardoel_ref as pr
OUT = os.path.join("results_devcheck", "pardoel"); PT = os.path.join(OUT, "parts"); R = []
for c in pr.COH:
    k = np.load(os.path.join(PT, f"{c}_const.npz")); ids = np.unique(np.load(os.path.join(dp.DATA, f"{c}.npz"))["subj"])
    for q in dp.CONF:
        z = np.load(os.path.join(PT, f"{c}_{q}.npz")); v = z["z"]; be = np.linalg.solve(k["A"].sum(0) + np.diag(k["pc"]), v[:, 2:].sum(0)); m = v[:, 1] + k["H"] @ be; assert len(ids) == len(v)
        R.append(pd.DataFrame({"cohort": c, "configuration": q, "participant": ids, "episodes": k["ep"], "credited": v[:, 0], "credited at matched moments": m, "credited at any moment": z["g"], "identified, original definition": z["identified"], "false triggers": z["false"], "cue-on steps": z["on"], "cue-on steps outside FoG": z["on outside"], "steps": z["steps"], "steps outside FoG": z["outside"], "window sensitivity": z["windows"][:, 0], "window specificity": z["windows"][:, 1], "window AUC": z["windows"][:, 2]}))
D = pd.concat(R, ignore_index=True); D.to_csv(os.path.join(OUT, "participant_level.csv"), index=False); T = pd.read_csv(os.path.join(OUT, "configurations.csv")).set_index(["set", "configuration"]); F = ["tdcsfog", "daphnet", "multimodal", "defog", "fogstar"]; w = 0
for l, cl in {"five": F, "seven": F + ["stanford", "abc"], "home": ["defog"], "two further": ["stanford", "abc"]}.items():
    for q in dp.CONF:
        d = D[D.cohort.isin(cl) & (D.configuration == q)].sum(numeric_only=True); e = d["episodes"]; t = T.loc[(l, q)]
        w = max(w, abs(100 * d["credited"] / e - t["credited before onset"]), abs(100 * d["credited at matched moments"] / e - t["matched"]), abs(100 * d["credited at any moment"] / e - t["general"]), abs(100 * d["cue-on steps"] / d["steps"] - t["cue-on time"]))
print(len(D), "rows, largest difference from the pooled table", f"{w:.1e}")
