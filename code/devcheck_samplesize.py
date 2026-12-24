import os
import numpy as np, pandas as pd
import devcheck_chancecorr as cc
from devcheck_ctl import OUTC
from scipy.stats import norm

T, _ = cc.terms(cc.COH[:3], "mean")
d = (T["Hobs"] - T["Hnull"]) - (T["D*obs"] - T["D*null"]); ep = T["ep"]
n = len(d); th = d.sum() / ep.sum()
u = d - th * ep
se = np.sqrt(n / (n - 1) * (u ** 2).sum()) / ep.sum()
sd_unit = se * np.sqrt(n)
rows = [{"quantity": "observed", "participants": n, "episodes": ep.sum(), "estimate_pp": 100 * th, "se_pp": 100 * se, "ci_lo": 100 * (th - 1.96 * se), "ci_hi": 100 * (th + 1.96 * se)}]
for delta in (0.024, th):
    for pw in (0.8, 0.9):
        N = (norm.ppf(0.975) + norm.ppf(pw)) ** 2 * sd_unit ** 2 / delta ** 2
        rows.append({"quantity": f"participants with episodes needed, {100 * pw:.0f}% power, two-sided 5%, analytic", "difference_pp": 100 * delta, "participants": int(np.ceil(N))})
rng = np.random.default_rng(2026)
def flip_p(dd, ee, m=999):
    t0 = abs(dd.sum() / ee.sum()); s = rng.choice((-1.0, 1.0), size=(m, len(dd)))
    return (1 + (np.abs((s * dd).sum(1) / ee.sum()) >= t0).sum()) / (m + 1)
shift = 0.024 - th
for N in (100, 150, 200, 250, 300):
    hits = 0; R = 400
    for _ in range(R):
        b = rng.integers(0, n, N); dd = d[b] + shift * ep[b]; ee = ep[b]
        hits += flip_p(dd, ee) < 0.05
    rows.append({"quantity": "simulated power, sign-flip test, participants resampled with the effect set to 2.4 points", "difference_pp": 2.4, "participants": N, "power": hits / R})
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "main_contrast_sample_size.csv"), index=False)
print(R.round(3).to_string(index=False))
