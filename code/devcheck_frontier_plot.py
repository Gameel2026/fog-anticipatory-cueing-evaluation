import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RC = os.path.join("results_devcheck", "controllers")
L = pd.read_csv(os.path.join(RC, "frontier_19targets_pooled3.csv"))
C = pd.read_csv(os.path.join(RC, "frontier_matched_fd_pooled3.csv"))
COL = {"H": "#257de0", "HGB-D": "#f47230", "D*": "#00b894", "A": "#f2a600", "Selected hybrid": "#ee7fac",
       "Start-sustain": "#008a17", "Fusion": "#6a4ce2", "H with off-delay": "#ec4647"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
P = L[(L.cohorts == "tdcsfog+daphnet+multimodal") & (L.seeds == "42+1+2+3+4")]
for s in P.controller.unique():
    g = P[P.controller == s].sort_values("FD/h")
    if s in COL:
        ax[0].plot(g["FD/h"], g["above chance %"], "-o", color=COL[s], lw=1.6 if s in ("H", "HGB-D") else 1, ms=3, label=s, zorder=3 if s in ("H", "HGB-D") else 2)
ax[0].axvspan(5, 30, color="#f0f0f0", zorder=0)
ax[0].axhline(0, color="#777777", lw=0.6)
ax[0].set_xscale("log"); ax[0].set_xticks([2, 5, 10, 20, 50, 100]); ax[0].set_xticklabels(["2", "5", "10", "20", "50", "100"]); ax[0].set_xlabel("False deliveries per hour"); ax[0].set_ylabel("Timely starts above chance (%)")
ax[0].set_title("a  Frontiers, 19 cue-on targets", loc="left", fontsize=8)
ax[0].legend(frameon=False, fontsize=6, ncol=2)
g = C[(C.x == "H") & (C.o == "HGB-D") & (C.seeds == "42+1+2+3+4") & (C.matching == "pooled curve") & C["inside both ranges"]]
ax[1].errorbar(g["FD/h"], g["difference pp"], yerr=[g["difference pp"] - g["lo"], g["hi"] - g["difference pp"]], fmt="o", color="#257de0", ms=4, capsize=2, lw=1)
ax[1].axhline(0, color="#777777", lw=0.6); ax[1].axvspan(5, 30, color="#f0f0f0", zorder=0); ax[1].set_xscale("log"); ax[1].set_xticks([10, 20, 30, 50, 90]); ax[1].set_xticklabels(["10", "20", "30", "50", "90"])
ax[1].set_xlabel("Matched false deliveries per hour"); ax[1].set_ylabel("H − HGB-D above chance (pp)")
ax[1].set_title("b  H − HGB-D at matched false-delivery rate", loc="left", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RC, "frontier_plot.png"), dpi=200)
print("saved")
