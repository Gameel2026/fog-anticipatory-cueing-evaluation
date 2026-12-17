import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
import mx3_twente as m3, mx4_reeval as m4, mx5_anticipation as m5
D = os.path.join(ROOT, "results_devcheck", "surr10k")
new = pd.concat([pd.read_csv(os.path.join(D, f"{c}_seed42.csv")) for c in ("daphnet", "multimodal", "fogstar", "defog", "tdcsfog")])
lab = {c: m5.LABEL[c] for c in new.cohort.unique()}
key = {"K1 coverage vs chance": "K1 detection", "K2 timely vs chance": "K2 anticipation", "H1 HGB vs chance": "H1 HGB vs chance", "A1 vs chance": "A1 vs chance"}
out = []
for fam, f, col in (("D", os.path.join(m4.OUT, "hypotheses_all_cohorts_seed42.csv"), "p_holm_15"),
                    ("A", os.path.join(m5.OUT, "hypotheses_all_cohorts_seed42.csv"), "p_holm"),
                    ("H", os.path.join(m5.OUT, "hypotheses_hgb_all_cohorts_seed42.csv"), "p_holm")):
    df = pd.read_csv(f); df["p_raw_10000"] = df["p_raw"]
    for r in new[new.family == fam].itertuples():
        i = df.index[(df.cohort == lab[r.cohort]) & (df.hypothesis == key[r.test])]
        df.loc[i, "p_raw_10000"] = r.p_10000
    ok = df["p_raw"].notna()
    df["p_holm_1000"] = df[col]
    df["p_holm_10000"] = m3.holm(df["p_raw_10000"].fillna(1.0).to_numpy()); df.loc[~ok, "p_holm_10000"] = np.nan
    df.insert(0, "family", fam)
    out.append(df[["family", "cohort", "hypothesis", "comparison", "observed", "reference_mean", "p_raw", "p_raw_10000", "p_holm_1000", "p_holm_10000"]])
res = pd.concat(out); res.to_csv(os.path.join(D, "holm_families_seed42_10000.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 28)
print(res.drop(columns="comparison").round(5).to_string(index=False))
