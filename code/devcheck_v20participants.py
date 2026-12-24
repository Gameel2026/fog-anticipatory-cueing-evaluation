import sys
CS = sys.argv[1].split(",") if len(sys.argv) > 1 else None; sys.argv = sys.argv[:1]
from devcheck_v19lib import *
from devcheck_ctl import cohort_meta, full_ev
R = []; PUB = {"three_windows_6s": "three-window rule", "single_window_2s": "single-window rule", "timely": "timely starts"}; NM = {"H": "GB-preFoG", "HGB-D": "GB-detect", "A": "RF-preFoG", "D*": "RF-detect"}
for c in CS or FIVE + TWO:
    P = Pool((c,)); ids = list(full_ev(cohort_meta(c)).subjects); q = [np.load(os.path.join("results_devcheck", "v20", "parts", f"{c}_seed{s}.npz")) for s in S]; Z = {f: sum(x[f].astype(float) for x in q) / 5 for f in q[0].files}; assert len(ids) == P.n == len(Z["hours"])
    for n, l in NM.items():
        for v, d in (("main", "smoothing and hysteresis"), ("raw", "window decisions")):
            for p in ("own", "eq", "0.05", "0.10", "0.20", "0.30", "0.40"):
                b = Z[f"{n}|{v}|{p}|burden"]; w = P.Z[0][0]; r = {u: Z[f"{n}|{v}|{p}|{u}"] for u in PUB}
                for i in range(P.n):
                    R.append({"cohort": c, "participant": ids[i], "controller": l, "cue": d, "operating point": {"own": "own", "eq": "equal cue-on time"}.get(p, f"cue-on time {float(p):.0%}" if p[0] == '0' else p), "episodes": int(P.ep[i]), **{f"{t}, {k}": x for u, t in PUB.items() for k, x in (("credited", r[u][i, 0]), ("expected by chance", r[u][i, 1] + r[u][i, 2:] @ w))}, "unnecessary cues": b[i, 0], "FoG windows with cue": b[i, 1], "FoG windows": int(Z["fog"][i]), "windows with cue": b[i, 2], "windows": int(Z["windows"][i]), "hours": Z["hours"][i]})
R = pd.DataFrame(R); R.round(4).to_csv(os.path.join("results_devcheck", "v20", "participant_level.csv" if CS is None else "_pl.csv"), index=False)
T = R[R.cue == "smoothing and hysteresis"].groupby(["cohort", "controller", "operating point"]).sum(); G = {l: k for k, l in NM.items()}; E = 0
for (c, l, p), x in T.iterrows():
    for u, t in PUB.items():
        o = P.rates([Z[f"{G[l]}|main|{'own' if p == 'own' else 'eq' if p.startswith('equal') else '%.2f' % (float(p.split()[-1][:-1]) / 100)}|{u}"]]) if c == P.cl[0] and u != "timely" else None
        if o is not None:
            E = max(E, abs(o["obs"][0] - 100 * x[f"{t}, credited"] / x.episodes), abs(o["null"][0] - 100 * x[f"{t}, expected by chance"] / x.episodes))
print(len(R), "rows; largest difference from the pooled function in the last cohort", E)
