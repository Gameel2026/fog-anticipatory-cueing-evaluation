import os
import numpy as np, pandas as pd
from devcheck_chancecorr import terms, COH, OUTC

T, _ = terms(COH[:3], "mean"); ep = T["ep"]
d = (T["Hobs"] - T["Hnull"]) - (T["D*obs"] - T["D*null"]); u = T["Hobs"] - T["D*obs"]
full = 100 * d.sum() / ep.sum(); fu = 100 * u.sum() / ep.sum()
lo = np.array([100 * (d.sum() - d[i]) / (ep.sum() - ep[i]) for i in range(len(d))])
lu = np.array([100 * (u.sum() - u[i]) / (ep.sum() - ep[i]) for i in range(len(u))])
R = pd.DataFrame({"quantity": ["H - D* above chance", "H - D* apparent"], "estimate": [full, fu], "lopo_min": [lo.min(), lu.min()], "lopo_max": [lo.max(), lu.max()],
                  "participants": len(d), "most_influential_change": [np.abs(lo - full).max(), np.abs(lu - fu).max()]})
R.to_csv(os.path.join(OUTC, "lopo_main_claim_pooled3.csv"), index=False); print(R.round(2).to_string(index=False))
