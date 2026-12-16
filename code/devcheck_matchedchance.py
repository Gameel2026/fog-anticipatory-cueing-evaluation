import os
import numpy as np, pandas as pd
import devcheck_inflation as di
from devcheck_ctl import mx5, mb, H_, D_, OUTC

COH = ("tdcsfog", "daphnet", "multimodal")
P = {"ep": [], "H": [], "D": [], "Hn": [], "Dn": []}
for c in COH:
    T = pd.read_csv(os.path.join(OUTC, c, f"seed{di.SEED}", "terms_inflation.csv"))
    xs = {n: di.curve(T, n)[0] for n in (H_, D_)}; lo, hi = max(min(v) for v in xs.values()), min(max(v) for v in xs.values())
    g0 = T[(T.controller == D_) & (T.variant == "burden") & (T.key == "primary")]
    mh, md = di.matched(T, H_, lo, hi), di.matched(T, D_, lo, hi)
    P["ep"].append(g0["episodes"].to_numpy()); P["H"].append(mh["timely_lead1"]); P["D"].append(md["timely_lead1"]); P["Hn"].append(mh["null_lead1"]); P["Dn"].append(md["null_lead1"])
P = {k: np.concatenate(v) for k, v in P.items()}; ep = P["ep"] / 100; keep = np.ones(len(ep), bool)
rows = []
for lab, d in (("H - D*, apparent", P["H"] - P["D"]), ("H - D*, expected by chance", P["Hn"] - P["Dn"]), ("H - D*, above chance", (P["H"] - P["Hn"]) - (P["D"] - P["Dn"]))):
    r = mb.invert(d[keep], ep[keep], mc=mx5.N_INV); rows.append({"quantity": lab, "est": r[0], "lo": r[3], "hi": r[4], "p": r[2]})
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "matched_fd_chance_seed42_pooled3.csv"), index=False); print(R.round(2).to_string(index=False))
