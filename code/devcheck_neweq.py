import os, sys, json
import numpy as np, pandas as pd
import devcheck_replication as dr
import mx_burden as mb, mx5_anticipation as mx5
PU, NEW = os.path.join("results_devcheck", "patient_units"), os.path.join("results_devcheck", "newref"); S = (42, 1, 2, 3, 4); N = {v: k for k, v in json.load(open(os.path.join(NEW, "names.json"))).items()}
SETS = {"three laboratory": ("tdcsfog", "daphnet", "multimodal"), "four laboratory": ("twente", "tdcsfog", "daphnet", "multimodal"), "original five": ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar"), "original six": ("twente", "tdcsfog", "daphnet", "multimodal", "defog", "fogstar"), "two further": ("stanford", "abc"), "seven": ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc"), "eight": ("twente", "tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc")}
SETS.update({c: (c,) for c in SETS["eight"]})
W = {"H": {"H": 1}, "D*": {"D*": 1}, "HGB-D": {"HGB-D": 1}, "A": {"A": 1}, "H - D*": {"H": 1, "D*": -1}, "HGB-D - D*": {"HGB-D": 1, "D*": -1}, "H - A": {"H": 1, "A": -1}, "H - HGB-D": {"H": 1, "HGB-D": -1}, "A - D*": {"A": 1, "D*": -1}, "target, mean": {"A": .5, "H": .5, "D*": -.5, "HGB-D": -.5}, "learner, mean": {"H": .5, "HGB-D": .5, "A": -.5, "D*": -.5}}
Z = {}
for c in SETS["eight"]:
    L = []
    for sd in S:
        z = dict(np.load(os.path.join(NEW, "twente", "patient_units", f"{c}_seed{sd}.npz") if c == "twente" else os.path.join(PU, f"{c}_seed{sd}.npz")))
        if c != "twente":
            q = np.load(os.path.join(NEW, "cues", f"{c}_seed{sd}.npz")); e = np.load(os.path.join("results_devcheck", "chancecorr", f"{c}_seed{sd}.npz"), allow_pickle=True)["esi"]
            for s, n in N.items():
                for tag, pt in (("eq", "equal"), ("ten", "ten")):
                    z[f"{pt}|{s}|old"] = z[f"{pt}|{s}|null"]; g = lambda w: np.bincount(e, weights=sum(a * q[f"{n}|burden|{k}|timely|{w}"].astype(float) for k, a in zip(q[f"{n}|mix|{tag}|keys"], q[f"{n}|mix|{tag}|w"])), minlength=len(z["ep"])); assert np.allclose(g("obs"), z[f"{pt}|{s}|obs"], atol=1e-4); z[f"{pt}|{s}|null"] = g("null")
        L.append(z)
    Z[c] = {k: np.mean([z.get(k, np.nan * L[0]["ep"]) for z in L], axis=0) for k in L[0]}
    for sd, z in zip(S, L):
        Z[c, sd] = z


def cell(cl, w, pt, nul, sd=None):
    ep = np.concatenate([Z[c]["ep"] for c in cl]); src = [Z[c] if sd is None else Z[c, sd] for c in cl]; d = np.concatenate([sum(v * (z[f"{pt}|{s}|obs"] - (z.get(f"{pt}|{s}|{nul}", z["ep"] * np.nan) if nul else 0)) for s, v in w.items()) for z in src]); k = ep > 0
    if np.isnan(d).any():
        return (np.nan,) * 4
    r = mb.invert(d[k], ep[k] / 100, mc=mx5.N_INV if sd is None else 20000); return r[0], r[3], r[4], r[2]


if __name__ == "__main__":
    rows = []
    for l, cl in SETS.items():
        ep = np.concatenate([Z[c]["ep"] for c in cl])
        for k, w in W.items():
            for pt in ("equal", "ten"):
                a, o, u = cell(cl, w, pt, "null"), cell(cl, w, pt, "old"), cell(cl, w, pt, None); sds = [cell(cl, w, pt, "null", sd)[0] for sd in S] if pt == "equal" else [np.nan]
                rows.append({"set": l, "quantity": k, "point": pt, "new": a[0], "lo": a[1], "hi": a[2], "p": a[3], "old": o[0], "old lo": o[1], "old hi": o[2], "apparent": u[0], "ap lo": u[1], "ap hi": u[2], "seed min": min(sds), "seed max": max(sds), "participants": int((ep > 0).sum()), "episodes": int(ep.sum())})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(NEW, "tables", "equal_cueon_old_new.csv"), index=False); f = lambda r, p: "" if np.isnan(r[p[0]]) else f"{r[p[0]]:.1f} [{r[p[1]]:.1f}, {r[p[2]]:.1f}]"
    R["NEW"] = R.apply(lambda r: f(r, ("new", "lo", "hi")), axis=1); R["OLD"] = R.apply(lambda r: f(r, ("old", "old lo", "old hi")), axis=1); R["seen"] = R.apply(lambda r: f(r, ("apparent", "ap lo", "ap hi")), axis=1); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    for pt in ("equal", "ten"):
        print("##", pt); print(R[(R.point == pt) & (R["set"].isin(list(SETS)) if pt == "equal" else R["set"].isin(list(SETS)[:7]))][["set", "quantity", "NEW", "p", "OLD", "seen", "seed min", "seed max", "participants", "episodes"]].round({"p": 4, "seed min": 1, "seed max": 1}).to_string(index=False))
