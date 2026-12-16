import os
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
rows = []
for c in ["tdcsfog", "defog", "fogstar", "multimodal", "daphnet"]:
    p = pd.read_csv(os.path.join(ROOT, "results_mx4", c, "metrics_seed42.csv")); s = pd.read_csv(os.path.join(ROOT, "results_mx4", c, "secondary_metrics.csv"))
    base = p[(p.controller == "controller (hysteresis)") & (p.merge_gap == "2 s")].iloc[0]
    rows.append({"cohort": c, "variant": "specificity floor 0.70, pre-FoG 4 s (primary)", "coverage_%": base["coverage_%"], "fd_per_h": base.false_deliveries_per_h, "cue_on_%": base["cue_on_%"]})
    for a in ("specificity floor 0.60", "specificity floor 0.80", "Pre-FoG 2 s", "Pre-FoG 6 s"):
        q = s[(s.analysis == a) & (s.merge_gap == "2 s")].iloc[0]
        rows.append({"cohort": c, "variant": a, "coverage_%": q["coverage_%"], "fd_per_h": q.false_deliveries_per_h, "cue_on_%": q["cue_on_%"],
                     "coverage_diff_pp": q["coverage_%"] - base["coverage_%"], "fd_diff_per_h": q.false_deliveries_per_h - base.false_deliveries_per_h})
R = pd.DataFrame(rows); R.to_csv(os.path.join(ROOT, "results_devcheck", "controllers", "d_floor_prefog_seed42.csv"), index=False)
print(R.round(2).to_string(index=False))
for a in ("Pre-FoG 2 s", "Pre-FoG 6 s"):
    g = R[R.variant == a]; print(a, round(g.coverage_diff_pp.min(), 2), round(g.coverage_diff_pp.max(), 2), round(g.fd_diff_per_h.min(), 2), round(g.fd_diff_per_h.max(), 2))
