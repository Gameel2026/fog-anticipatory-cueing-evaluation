import sys
A_ = sys.argv[1:]; sys.argv = sys.argv[:1]
from devcheck_v21main import *
RN = {"three_windows_6s": "3W", "single_window_2s": "1W", "timely": "timely"}


def share(P, l, n, p, u, pre):
    mk = lambda k: [sum(w * z(c, f"{a}|{p}|{u}|{k}", pre) for a, w in W[n].items()) for c in SETS[l]]
    o, m = P.totals(mk("z")); return 100 * (o - m) / np.where(np.abs(o) < 1e-9, np.nan, o), 100 * o / np.maximum(P.E, 1), 100 * (o - m) / np.maximum(P.E, 1)


R = []
for pre in (8, 20):
    for l in ("three", "five", "home", "two further"):
        P = pool(SETS[l], "const" if pre == 8 else f"x{pre}")
        for n in ("H", "HGB-D"):
            for p in PT:
                q = {u: share(P, l, n, p, u, pre) for u in RU}
                for u in RU[:2]:
                    d = q["timely"][0] - q[u][0]; v = P.bca(d); f = d[np.isfinite(d)]
                    R.append({"exclusion": pre / 2, "set": l, "controller": NM[n], "point": p, "rule": RN[u], "rule share": P.bca(q[u][0]), "timely share": P.bca(q["timely"][0]), "difference": v, "resamples <= 0 (%)": 100 * np.mean(f <= 0), "undefined": int((~np.isfinite(d)).sum()), "timely starts (%)": q["timely"][1][0], "timely approach (pp)": q["timely"][2][0]})
D = pd.DataFrame(R)
for k in ("rule share", "timely share", "difference"):
    for i, s in enumerate(("", " lo", " hi")):
        D[k + s + "_"] = [x[i] for x in D[k]]
F = D.drop(columns=["rule share", "timely share", "difference"]).rename(columns=lambda c: c.rstrip("_")); F.to_csv(os.path.join(O1, "approach_share_by_measure.csv"), index=False)
for k in ("rule share", "timely share", "difference"):
    D[k] = [f1(x) for x in D[k]]
print(D[[c for c in D if not c.endswith("_")]].round(1).to_string(index=False))
