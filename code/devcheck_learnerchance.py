import os
import pandas as pd
import devcheck_chancecorr as cc

rows = []
for c in list(cc.COH) + ["pooled3"]:
    cl = cc.COH[:3] if c == "pooled3" else (c,)
    T, _ = cc.terms(cl, "mean"); ep = T["ep"] / 100
    for lab, x, o in (("H vs A", "H", "A"), ("HGB-D vs D*", "HGB-D", "D*")):
        u = cc.ci(T[x + "obs"] - T[o + "obs"], ep); a = cc.ci((T[x + "obs"] - T[x + "null"]) - (T[o + "obs"] - T[o + "null"]), ep)
        rows.append({"cohort": c, "comparison": lab, "apparent": u[0], "u_lo": u[1], "u_hi": u[2], "above chance": a[0], "a_lo": a[1], "a_hi": a[2], "a_p": a[3]})
R = pd.DataFrame(rows); R.to_csv(os.path.join(cc.OUTC, "learner_above_chance_by_cohort.csv"), index=False); print(R.round(2).to_string(index=False))
