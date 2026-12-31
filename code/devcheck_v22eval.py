"""Evaluation at home of the controllers of devcheck_v22transfer.py at their frozen operating points, beside the controllers trained at home (seed 42, own operating point)."""
import os, pickle
import numpy as np, pandas as pd
import devcheck_replication as dr
import devcheck_refit as rf, devcheck_v19lib as lib, mx_burden as mb
from devcheck_v21parts import General, RU
from devcheck_v21real import both
from devcheck_v21main import divide, NM
OUT = os.path.join("results_devcheck", "v22"); LV = ("primary", "0.05", "0.10", "0.20", "0.30", "0.40")
R, ev = rf.make("defog"); G = General(ev); si, esi, ns = mb._index(ev); fog = ev.fog.astype(bool); bc = lambda a: np.bincount(si, weights=np.asarray(a, float), minlength=ns); hours = bc(np.ones(ev.n)) * 0.5 / 3600; P = lib.Pool(("defog",)); assert P.n == ns
S = {f"frozen, {r} Hz": pickle.load(open(os.path.join(OUT, f"cues_{r}.pkl"), "rb")) for r in ("128", "100")}; home = pickle.load(open(os.path.join("results_devcheck", "v20", "cues", "defog_seed42.pkl"), "rb")); S["trained at home"] = {"cues": home}
rat = lambda a, b: P.bca((P.B @ a) / np.maximum(P.B @ b, 1e-9)); three = lambda k, v: {k + s: v[i] for i, s in enumerate(("", " lo", " hi"))}; M, rows = {}, []
for t, d in S.items():
    for n in ("H", "HGB-D", "A", "D*"):
        for p in LV:
            q = np.unpackbits(d["cues"][n, "main", p][0], count=d["cues"][n, "main", p][1]).astype(bool); o = both(R, G, ev, q); M[t, n, p] = dict(o, fd=mb.false_deliveries(ev, q), on=bc(q), fog=bc(q & fog))
names = {**{n: {n: 1} for n in ("H", "HGB-D", "A", "D*")}, "H - HGB-D": {"H": 1, "HGB-D": -1}}
for t in S:
    for n, w in names.items():
        for p in LV:
            g = lambda k: sum(v * M[t, a, p][k] for a, v in w.items()); b = {**three("unnecessary cues/h", rat(g("fd"), hours)), **three("FoG time", rat(100 * g("fog"), bc(fog))), **three("cue-on time", rat(100 * g("on"), bc(np.ones(ev.n))))}
            for u in RU:
                z = [g((u, "z"))]; D = divide(P, z, [g((u, "g"))]); f = P.flip(z); rows.append({"controllers": t, "controller": NM.get(n, "GB-preFoG - GB-detect"), "point": p, "rule": u, **{k + s: v[i] for k, v in D.items() for i, s in enumerate(("", " lo", " hi"))}, "above matched, sign flip lo": f[1], "above matched, sign flip hi": f[2], "above matched p": f[3], **b})
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "frozen_transfer.csv"), index=False); f = lib.f1; q = T[T.point == "primary"]; print("participants", ns, "with episodes", int((P.ep > 0).sum()), "episodes", int(P.ep.sum()), "hours", round(hours.sum(), 2))
for u, x in q.groupby("rule", sort=False):
    y = x[["controllers", "controller"]].copy()
    for k in ("credited", "general", "situation", "approach", "matched share"): y[k] = [f(v) for v in x[[k, k + " lo", k + " hi"]].to_numpy()]
    print("\n" + u); print(y.to_string(index=False))
x = q[q.rule == "timely"]; y = x[["controllers", "controller"]].copy()
for k in ("cue-on time", "unnecessary cues/h", "FoG time"): y[k] = [f(v) for v in x[[k, k + " lo", k + " hi"]].to_numpy()]
y["above matched"] = [f(v) for v in x[["approach", "above matched, sign flip lo", "above matched, sign flip hi"]].to_numpy()]; print("\ncost"); print(y.to_string(index=False))
