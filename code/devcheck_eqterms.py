import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
import mx5_anticipation as mx5
C = os.path.join(ROOT, "results_devcheck", "controllers")
OUTR = os.path.join(ROOT, "results_devcheck", "robustness"); os.makedirs(OUTR, exist_ok=True)
SEEDS = (42, 1, 2, 3, 4)
CTL = {"A anticipation controller": "A", "HGB anticipation controller": "H", "HGB detection model": "HGB-D", "D* detection model": "D*"}
COH6 = ("twente", "tdcsfog", "defog", "fogstar", "multimodal", "daphnet")


def eq(c, seed):
    t = pd.read_csv(os.path.join(C, c, f"seed{seed}", "terms_base.csv")); t = t[t.variant == "burden"]
    cs = float(t.c_star.iloc[0]); out = {}
    for n, s in CTL.items():
        g = t[t.controller == n]; keys = list(dict.fromkeys(g.key))
        xs = [g[g.key == k].on_windows.sum() / g[g.key == k].windows.sum() for k in keys]
        cnt = [g[g.key == k].sort_values("subject")[["fd", "timely_lead1", "on_windows", "windows", "hours", "episodes"]].to_numpy().T for k in keys]
        out[s] = mx5.interp_counts(xs, cnt, cs)
    subj = np.sort(t[t.controller == "D* detection model"].subject.unique())
    return out, subj, cs


def at_key(c, seed, key):
    t = pd.read_csv(os.path.join(C, c, f"seed{seed}", "terms_base.csv")); t = t[(t.variant == "burden") & (t.key == key)]
    return {s: (t[t.controller == n].fd.sum() / t[t.controller == n].hours.sum(), t[t.controller == n].on_windows.sum() / t[t.controller == n].windows.sum()) for n, s in CTL.items()}
