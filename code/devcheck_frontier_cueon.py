import os
import numpy as np, pandas as pd
from devcheck_ctl import mx5, OUTC

GRID = (5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0)
L = pd.read_csv(os.path.join(OUTC, "frontier_19targets_pooled3.csv"))
L = L[L.seeds == "42+1+2+3+4"]
rows = []
for s, g in L.groupby("controller", sort=False):
    xs = g["FD/h"].to_numpy(); ys = g[["cue-on %", "FoG time %"]].to_numpy()
    for x in GRID:
        v = mx5.interp_counts(xs, list(ys), x)
        rows.append({"controller": s, "FD/h": x, "cue-on %": v[0], "FoG time %": v[1], "inside range": xs.min() <= x <= xs.max()})
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "frontier_cueon_at_matched_fd_pooled3.csv"), index=False)
print(R[R.controller.isin(["H", "HGB-D", "Start-sustain", "H with off-delay"]) & R["FD/h"].between(12.5, 40)].round(1).to_string())
