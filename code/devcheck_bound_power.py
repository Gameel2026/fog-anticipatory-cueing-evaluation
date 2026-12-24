import os
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "devcheck_info.py")).read()
exec(_src[:_src.index("def null_sets(")])
from scipy.integrate import quad
REPS = int(os.environ.get("REPS", "60"))
pats = np.unique(PAT); npat = len(pats)


def jk(blocks, sets, f):
    full = d_sets(blocks, sets); J = [d_sets(blocks, sets, drop=p) for p in pats]
    est = f(full); v = np.array([f(j) for j in J]); se = np.sqrt((npat - 1) / npat * ((v - v.mean()) ** 2).sum())
    return est, est - 1.96 * se


def d_true(delta):
    g = lambda x: 0.5 * (norm.pdf(x) - norm.pdf(x - delta)) ** 2 / (norm.pdf(x) + norm.pdf(x - delta))
    return quad(g, -12, 12 + delta, limit=200)[0]


rng = np.random.default_rng(20261218)
rows = []
for delta in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5):
    for r in range(REPS):
        S = rng.standard_normal((len(PT), 20)); S[LAB, 0] += delta
        e, lo = jk({"S": S}, {"S": ["S"]}, lambda d: d["S"])
        rows.append({"cohort": cohort, "simulation": "DHP alone, 20 components", "delta": delta, "true DHP": d_true(delta), "rep": r, "estimate": e, "lo": lo})
    log(f"DHP alone delta {delta}: detected {np.mean([x['lo'] > 0 for x in rows if x['delta'] == delta and x['simulation'].startswith('DHP')]):.2f}")
A = np.asarray(F4[PT], np.float64)
for delta in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5):
    for r in range(REPS):
        X = rng.standard_normal((len(PT), 10)); X[LAB, 0] += delta
        e, lo = jk({"A": A, "X": X}, {"A": ["A"], "A + X": ["A", "X"]}, lambda d: d["A + X"] - d["A"])
        rows.append({"cohort": cohort, "simulation": "gain over real A (20) with 10 added components", "delta": delta, "true DHP": d_true(delta), "rep": r, "estimate": e, "lo": lo})
    log(f"gain delta {delta}: mean dD {np.mean([x['estimate'] for x in rows if x['delta'] == delta and x['simulation'].startswith('gain')]):.3f}")
R = pd.DataFrame(rows)
R["patients"], R["pairs"] = npat, int(LAB.sum())
R.to_csv(os.path.join(OUTD, f"{cohort}__bound_power_reps.csv"), index=False)
out = []
for sim, g in R.groupby("simulation", sort=False):
    nullm = g[g.delta == 0.0].estimate.mean()
    for d, h in g.groupby("delta"):
        crit = h.lo > 0 if sim.startswith("DHP") else (h.lo - nullm) > 0
        out.append({"cohort": cohort, "simulation": sim, "delta": d, "true DHP of the shift": h["true DHP"].iloc[0], "mean estimate": h.estimate.mean(),
                    "mean estimate minus null": h.estimate.mean() - nullm, "power": crit.mean(), "reps": len(h), "patients": npat, "pairs": int(LAB.sum())})
O = pd.DataFrame(out)
for sim, g in O.groupby("simulation", sort=False):
    g = g.sort_values("delta"); pw = g.power.to_numpy(); x = (g["mean estimate"] if sim.startswith("DHP") else g["mean estimate minus null"]).to_numpy()
    k = np.flatnonzero(pw >= 0.8)
    if len(k) and k[0] > 0:
        j = k[0]; t = (0.8 - pw[j - 1]) / (pw[j] - pw[j - 1]) if pw[j] > pw[j - 1] else 1.0
        val = x[j - 1] + t * (x[j] - x[j - 1])
    else:
        val = np.nan if not len(k) else x[k[0]]
    O.loc[g.index, "detectable at 80% power (interpolated)"] = val
O.to_csv(os.path.join(OUTD, f"{cohort}__bound_power.csv"), index=False)
print(O.round(3).to_string(index=False)); log("saved")
