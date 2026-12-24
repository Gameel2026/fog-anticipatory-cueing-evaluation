import os
import numpy as np, pandas as pd
RD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_devcheck")
K = {"delta": "delta", "true DHP of the shift": "true DHP", "mean estimate": "mean estimate", "mean estimate minus null": "mean estimate minus null", "power": "power",
     "detectable at 80% power (interpolated)": "detectable at 80% power", "patients": "participants", "pairs": "pairs", "reps": "reps"}
R = []
for c in ("twente", "tdcsfog", "defog", "fogstar", "multimodal", "daphnet"):
    O = pd.read_csv(os.path.join(RD, f"{c}__bound_power.csv"))
    R.append(O[["cohort", "simulation"] + list(K)].rename(columns=K).sort_values(["simulation", "delta"], kind="stable"))
R = pd.concat(R); R.to_csv(os.path.join(RD, "bound_power_summary.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); print(R.round(3).to_string(index=False))
