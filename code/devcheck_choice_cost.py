import os
import numpy as np, pandas as pd
import devcheck_bca as bc
OC, PU = "results_devcheck/controllers", "results_devcheck/patient_units"
CT = {"D*": "D* detection model", "HGB-D": "HGB detection model", "A": "A anticipation controller", "H": "HGB anticipation controller"}; S = (42, 1, 2, 3, 4)
rows, picks = [], []
SETS = [(c, (c,)) for c in ("tdcsfog", "daphnet", "multimodal", "fogstar", "defog", "stanford", "abc")] + [("three screened laboratory", ("tdcsfog", "daphnet", "multimodal")), ("two further", ("stanford", "abc"))]
for lab, cl in SETS:
    conv = {k: [] for k in CT}; Z = {}
    for c in cl:
        T = [pd.read_csv(f"{OC}/{c}/seed{s}/terms_inflation.csv") for s in S]; zs = [np.load(f"{PU}/{c}_seed{s}.npz") for s in S]
        for k, n in CT.items():
            conv[k].append(np.mean([t[(t.controller == n + ", capped") & (t.variant == "burden") & (t.key == "primary")].timely_raw.to_numpy() for t in T], axis=0))
        for q in zs[0].files:
            Z.setdefault(q, []).append(np.mean([z[q] for z in zs], axis=0))
    conv = {k: np.concatenate(v) for k, v in conv.items()}; Z = {k: np.concatenate(v) for k, v in Z.items()}; E = Z["ep"].sum(); h = Z["hours"].sum()
    for k in CT:
        rows.append({"set": lab, "controller": k, "conventional timely %": 100 * conv[k].sum() / E, "above chance %, equal cue-on": 100 * (Z[f"equal|{k}|obs"] - Z[f"equal|{k}|null"]).sum() / E, "unnecessary cues/h": Z[f"equal|{k}|fd"].sum() / h, "FoG time under cue %": 100 * Z[f"equal|{k}|fogon"].sum() / Z["fog"].sum()})
    v = {k: conv[k].sum() for k in CT}; win = max(v, key=v.get); n = len(Z["ep"]); rng = np.random.default_rng(2026); B = [rng.integers(0, n, n) for _ in range(2000)]
    how = pd.Series([max(CT, key=lambda k: conv[k][b].sum()) for b in B]).value_counts(normalize=True).round(2).to_dict()
    for alt in ("HGB-D",):
        if win != alt:
            f = lambda b: (Z[f"equal|{win}|fd"] - Z[f"equal|{alt}|fd"])[b].sum() / Z["hours"][b].sum(); r = bc.bca(f, B, n); g = bc.bca(lambda b: 100 * (Z[f"equal|{win}|fogon"] - Z[f"equal|{alt}|fogon"])[b].sum() / Z["fog"][b].sum(), B, n)
            t = bc.bca(lambda b: 100 * ((Z[f"equal|{win}|obs"] - Z[f"equal|{win}|null"]) - (Z[f"equal|{alt}|obs"] - Z[f"equal|{alt}|null"]))[b].sum() / Z["ep"][b].sum(), B, n)
            picks.append({"set": lab, "conventional choice": win, "chosen in bootstrap": how, "compared with": alt, "extra unnecessary cues/h": f"{r[0]:.1f} [{r[3]:.1f}, {r[4]:.1f}]", "FoG time pp": f"{g[0]:.1f} [{g[3]:.1f}, {g[4]:.1f}]", "timely above chance pp": f"{t[0]:.1f} [{t[3]:.1f}, {t[4]:.1f}]"})
        else:
            picks.append({"set": lab, "conventional choice": win, "chosen in bootstrap": how})
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_columns", 20)
R, P = pd.DataFrame(rows), pd.DataFrame(picks); R.to_csv(f"{PU}/choice_cost_levels.csv", index=False); P.to_csv(f"{PU}/choice_cost.csv", index=False)
print(R.round(1).to_string(index=False)); print(P.to_string(index=False))
