import os, sys
sys.argv = sys.argv[:1] + ["x"]
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd
import devcheck_chancecorr as cc
OUTR = os.path.join(ROOT, "results_devcheck", "robustness")
L = os.path.join(OUTR, "lead")
rows = []
for band in ("1-2 s", "2.5-4 s", "all"):
    T = {}
    for c in cc.COH[:3]:
        zs = [dict(np.load(os.path.join(L, f"{c}_seed{sd}.npz"))) for sd in cc.SEEDS]
        z0 = zs[0]; e = z0["esi"]; ns = len(z0["hours"])
        for s in ("H", "HGB-D", "D*"):
            for q in ("obs", "null"):
                f = (lambda z: z[f"{s}|1-2 s|{q}"] + z[f"{s}|2.5-4 s|{q}"]) if band == "all" else (lambda z: z[f"{s}|{band}|{q}"])
                T.setdefault(s + q, []).append(np.mean([np.bincount(e, weights=f(z), minlength=ns) for z in zs], axis=0))
        T.setdefault("ep", []).append(np.bincount(e, minlength=ns).astype(float))
    T = {k: np.concatenate(v) for k, v in T.items()}; keep = T["ep"] > 0; T = {k: v[keep] for k, v in T.items()}; ep = T["ep"] / 100
    ex = {s: T[s + "obs"] - T[s + "null"] for s in ("H", "HGB-D", "D*")}
    for lab, d in (("H - D* above chance", ex["H"] - ex["D*"]), ("HGB-D - D* above chance (learner)", ex["HGB-D"] - ex["D*"]), ("H - HGB-D above chance (target)", ex["H"] - ex["HGB-D"]), ("H - D* apparent", T["Hobs"] - T["D*obs"])):
        e_, lo, hi, p = cc.ci(d, ep); rows.append({"lead": band, "quantity": lab, "est": e_, "lo": lo, "hi": hi, "p": p})
    for s in ("H", "D*", "HGB-D"):
        rows.append({"lead": band, "quantity": f"{s} timely % / chance %", "est": 100 * T[s + "obs"].sum() / T["ep"].sum(), "lo": 100 * T[s + "null"].sum() / T["ep"].sum()})
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUTR, "lead_split.csv"), index=False); pd.set_option("display.width", 200); print(D.round(2).to_string(index=False))
