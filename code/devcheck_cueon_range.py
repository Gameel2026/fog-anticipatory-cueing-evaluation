import numpy as np, pandas as pd
from devcheck_eqterms import *
rows = []
for c in COH6:
    for key in ("0.05", "0.10", "primary"):
        V = [at_key(c, sd, key) for sd in SEEDS]
        for s in CTL.values():
            rows.append({"cohort": c, "target": key, "controller": s, "FD/h": np.mean([v[s][0] for v in V]), "realised cue-on %": 100 * np.mean([v[s][1] for v in V])})
    E = [eq(c, sd) for sd in SEEDS]
    for s in CTL.values():
        m = np.mean([e[0][s] for e in E], axis=0)
        rows.append({"cohort": c, "target": "equal realised", "controller": s, "FD/h": m[0].sum() / m[4].sum(), "realised cue-on %": 100 * np.mean([e[2] for e in E])})
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTR, "cueon_target_range.csv"), index=False)
pd.set_option("display.width", 200)
print(R.pivot_table(index=["cohort", "controller"], columns="target", values="FD/h").round(1).to_string())
print(R.pivot_table(index=["cohort"], columns="target", values="realised cue-on %").round(1).to_string())
for t in ("0.05", "0.10", "primary", "equal realised"):
    g = R[R.target == t]; print(t, "FD/h range", round(g["FD/h"].min(), 1), round(g["FD/h"].max(), 1), "| cue-on range", round(g["realised cue-on %"].min(), 1), round(g["realised cue-on %"].max(), 1))
