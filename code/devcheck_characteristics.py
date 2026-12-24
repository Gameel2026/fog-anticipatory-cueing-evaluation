import os, pickle
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
import mx4_reeval as m4
K = os.path.join(m4.KAGGLE, "Competition Dataset")
rows = []


def summ(c, df, age, sex, dur, hy, src):
    f = lambda v: f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}" if len(v) else "not reported"
    rows.append({"cohort": c, "participants": len(df), "age, years": f(df[age].dropna()) if age else "not reported",
                 "men/women": f"{int((df[sex] == 'M').sum())}/{int((df[sex] == 'F').sum())}" if sex else "not reported",
                 "disease duration, years": f(df[dur].dropna()) if dur else "not reported",
                 "Hoehn and Yahr": (f"{np.median(df[hy].dropna()):g} [{df[hy].min():g}-{df[hy].max():g}] (median [range])" if hy else "not reported"),
                 "missing": "; ".join(f"{k} {int(df[k].isna().sum())}" for k in (age, dur, hy) if k and df[k].isna().any()), "source": src})


mp = pd.read_csv(os.path.join(m4.KAGGLE, "daphnet_format", "kaggle_subject_mapping.csv"))
subj = pd.read_csv(os.path.join(K, "subjects.csv"))
for c, folder in (("tdcsfog", "tdcsfog_back"), ("defog", "defog_back")):
    meta = pickle.load(open(os.path.join(m4.OUT, c, "checkpoints", "cohort.pkl"), "rb"))[0]
    used = set(zip(meta["subject"], meta["run"]))
    m = mp[mp.folder == folder].copy(); m["s"] = m.S.str[1:3].astype(int); m["r"] = m.S.str[4:6].astype(int)
    m = m[[(a, b) in used for a, b in zip(m.s, m.r)]]
    first = m.sort_values(["s", "Visit"]).groupby("s").first().reset_index()
    rec = []
    for r in first.itertuples():
        g = subj[subj.Subject == r.Subject]
        g2 = g[g.Visit == r.Visit] if g.Visit.notna().any() and (g.Visit == r.Visit).any() else g.iloc[:1]
        rec.append(g2.iloc[0])
    df = pd.DataFrame(rec)
    assert len(df) == meta["subject"].nunique()
    summ(c, df, "Age", "Sex", "YearsSinceDx", None, "subjects.csv of the release (first included visit)")
meta = pickle.load(open(os.path.join(m4.OUT, "fogstar", "checkpoints", "cohort.pkl"), "rb"))[0]
cl = pd.read_csv(os.path.join(ROOT, "FoG STAR", "clinical_data.csv"))
df = cl[cl.subjectID.isin(meta["subject"].unique())]
assert len(df) == meta["subject"].nunique()
summ("fogstar", df, "age", "gender", "disease_duration", "h_y", "clinical_data.csv of the release")
R = pd.DataFrame(rows); R.to_csv(os.path.join(ROOT, "results_devcheck", "participant_characteristics_metadata.csv"), index=False)
print(R.to_string(index=False))
