import os, pickle
import pandas as pd
V = os.path.join("results_devcheck", "v21"); D = pickle.load(open(os.path.join(V, "cue_time_units.pkl"), "rb")); pl = pd.read_csv(os.path.join("results_devcheck", "v20", "participant_level.csv"), dtype=str); O = []
NM = {"H": "GB-preFoG", "HGB-D": "GB-detect", "A": "RF-preFoG", "D*": "RF-detect"}
PT = {"own": "own", "eq": "equal cue-on time", "target10": "cue-on target 10%", "0.05": "cue-on time 5%", "0.10": "cue-on time 10%", "0.20": "cue-on time 20%", "0.30": "cue-on time 30%", "0.40": "cue-on time 40%"}
for c, d in D.items():
    ids = list(dict.fromkeys(pl[pl.cohort == c].participant)); assert len(ids) == len(d["w"])
    for k, v in d.items():
        if isinstance(k, tuple):
            O.append(pd.DataFrame({"cohort": c, "participant": ids, "controller": NM[k[0]], "operating point": PT[k[1]], "unnecessary cues": v[:, 0], "seconds in unnecessary cues": v[:, 1] / 2, "windows with cue outside tolerance zones": v[:, 3], "windows with cue outside FoG": v[:, 4], "FoG windows with cue": v[:, 5], "windows with cue": v[:, 6], "FoG windows": d["fog"].astype(int), "windows": d["w"].astype(int)}))
T = pd.concat(O).round(4); T.to_csv(os.path.join(V, "cue_time_participants.csv"), index=False); x = pl[pl.cue == "smoothing and hysteresis"].merge(T, on=["cohort", "participant", "controller", "operating point"], suffixes=("", "_t"))
print(len(T), len(x), (x["unnecessary cues"].astype(float) - x["unnecessary cues_t"]).abs().max(), (x["windows"].astype(float) - x["windows_t"]).abs().max())
