import os
import numpy as np, pandas as pd
from devcheck_chancecorr import terms, ci, COH, SEEDS, NAMES, OUT, OUTC

cl = COH[:3]
T, Tall = terms(cl, "mean"); ep = T["ep"] / 100; hr = Tall["hours"]
fw = np.concatenate([np.load(os.path.join(OUT, f"{x}_seed{SEEDS[0]}_fog.npz"))["fogw"] for x in cl])
fo = {s: np.concatenate([np.mean([np.load(os.path.join(OUT, f"{x}_seed{d}_fog.npz"))[s] for d in SEEDS], axis=0) for x in cl]) for s in NAMES.values()}
lev = lambda s, q: 100 * T[s + q].sum() / T["ep"].sum()
rows = []
for x, o in (("H", "D*"), ("HGB-D", "D*"), ("H", "HGB-D"), ("H", "A")):
    a = ci(T[x + "obs"] - T[o + "obs"], ep); c = ci(T[x + "null"] - T[o + "null"], ep); b = ci((T[x + "obs"] - T[x + "null"]) - (T[o + "obs"] - T[o + "null"]), ep)
    f = ci(Tall[x + "fd"] - Tall[o + "fd"], hr); d = ci(Tall[x + "deliv"] - Tall[o + "deliv"], hr); g = ci(fo[x] - fo[o], fw / 100)
    rows.append({"contrast": f"{x} - {o}", "x timely %": lev(x, "obs"), "o timely %": lev(o, "obs"), "apparent": a[0], "ap_lo": a[1], "ap_hi": a[2], "ap_p": a[3],
                 "chance": c[0], "ch_lo": c[1], "ch_hi": c[2], "above": b[0], "ab_lo": b[1], "ab_hi": b[2], "ab_p": b[3], "FD/h": f[0], "f_lo": f[1], "f_hi": f[2],
                 "deliveries/h": d[0], "d_lo": d[1], "d_hi": d[2], "FoG time": g[0], "g_lo": g[1], "g_hi": g[2], "g_p": g[3]})
for s in ("H", "D*", "HGB-D", "A"):
    b = ci(T[s + "obs"] - T[s + "null"], ep)
    rows.append({"contrast": f"{s} - chance", "x timely %": lev(s, "obs"), "o timely %": lev(s, "null"), "above": b[0], "ab_lo": b[1], "ab_hi": b[2], "ab_p": b[3],
                 "FD/h": Tall[s + "fd"].sum() / hr.sum(), "deliveries/h": Tall[s + "deliv"].sum() / hr.sum(), "FoG time": 100 * fo[s].sum() / fw.sum()})
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "equal_cueon_chance_corrected_pooled3_table.csv"), index=False)
print(R.round(2).to_string(index=False))
