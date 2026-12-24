import os
import pandas as pd
from scipy.stats import spearmanr
ROOT = os.path.dirname(os.path.abspath(__file__)); RD = os.path.join(ROOT, "results_devcheck")
rows = []
for c in ("twente", "tdcsfog", "defog", "fogstar", "multimodal", "daphnet"):
    b = pd.read_csv(os.path.join(RD, f"{c}__bound_all.csv"))
    d = b[(b.quantity == "D [A]")].iloc[0]; a = b[(b.analysis == "pair AUC (GroupKFold-5 RF)") & (b.quantity == "A")].iloc[0]
    rows.append({"cohort": c, "DHP [A]": d.estimate, "DHP lo": d.lo, "DHP hi": d.hi, "pair AUC RF [A]": a.estimate})
R = pd.DataFrame(rows); rho, p = spearmanr(R["DHP [A]"], R["pair AUC RF [A]"])
R["spearman rho"], R["spearman p"] = rho, p
R.to_csv(os.path.join(RD, "separability_rank.csv"), index=False); print(R.round(3).to_string(index=False))
