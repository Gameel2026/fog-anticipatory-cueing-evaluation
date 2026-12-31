"""Frozen controllers at home: GB-preFoG against GB-detect at equal realised cue-on time (interpolated between the frozen points), as a check of the direction of the main result after transfer."""
import os, pickle
import numpy as np, pandas as pd
import devcheck_replication as dr
import devcheck_refit as rf, devcheck_v19lib as lib, mx_burden as mb
from devcheck_newref import credit
from devcheck_episodes import weights
OUT = os.path.join("results_devcheck", "v22"); LV = ("0.05", "0.10", "0.20", "0.30", "0.40", "primary"); R, ev = rf.make("defog"); si, esi, ns = mb._index(ev); fog = ev.fog.astype(bool); bc = lambda a: np.bincount(si, weights=np.asarray(a, float), minlength=ns); h = bc(np.ones(ev.n)) * 0.5 / 3600; P = lib.Pool(("defog",)); C = pickle.load(open(os.path.join(OUT, "cues_128.pkl"), "rb"))["cues"]; M = {}; rows = []
for n in ("H", "HGB-D"):
    for p in LV:
        q = np.unpackbits(C[n, "main", p][0], count=C[n, "main", p][1]).astype(bool); M[n, p] = (q.mean(), R.parts(credit(ev, R.p.ctrl, q, "timely").astype(float), credit(ev, R.p.at, q, "timely").astype(float)), mb.false_deliveries(ev, q), bc(q & fog))
    print(n, [round(float(M[n, p][0]), 3) for p in LV])
rat = lambda a, b: P.bca((P.B @ a) / np.maximum(P.B @ b, 1e-9))
for x in (0.10, 0.20, rf.cstar("defog", 42), 0.30, 0.40):
    v = {}
    for n in ("H", "HGB-D"):
        i, j, w = weights([M[n, p][0] for p in LV], x); v[n] = [(1 - w) * M[n, LV[i]][k] + w * M[n, LV[j]][k] for k in (1, 2, 3)]
    d = [a - b for a, b in zip(v["H"], v["HGB-D"])]; a = P.flip([d[0]]); b, c = rat(d[1], h), rat(100 * d[2], bc(fog)); g = P.flip([v["H"][0]]); e = P.flip([v["HGB-D"][0]]); rows.append((x, *b, *c, *a[:3], *g[:3], *e[:3])); print(x, "cues/h", lib.f1(b), "FoG time", lib.f1(c), "timely difference", lib.f1(a), "GB-preFoG", lib.f1(g), "GB-detect", lib.f1(e), flush=True)
pd.DataFrame(rows, columns=["cue-on"] + [f"{a}{b}" for a in ("unnecessary cues/h", "FoG time", "timely difference", "GB-preFoG above matched", "GB-detect above matched") for b in ("", " lo", " hi")]).to_csv(os.path.join(OUT, "frozen_equal_cueon.csv"), index=False)
