import os, sys, glob, json
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE); sys.path.insert(0, HERE)
COH = sys.argv[1:] or ["stanford", "abc"]
sys.argv = [sys.argv[0]]
import numpy as np, pandas as pd
import mx3_twente as m3
import mx4_reeval as m4

m4.OUT = os.path.join(HERE, "results_devcheck", "external")
STAN = os.path.join(HERE, "Stanford dataset", "imu-fog-detection-main", "data", "raw", "imus6_subjects7")
ABC = os.path.join(HERE, "ABC turning dataset", "imu", "IMU")


def load_stanford():
    out, run = [], {}
    for f in sorted(glob.glob(os.path.join(STAN, "*.xlsx"))):
        x = pd.read_excel(f); s = int(x["subject_ID"].iloc[0])
        lab = np.where(x["freeze_label"].to_numpy() == 1, 2, 1)
        lab = m4.merge_gaps(lab, 128)
        sig = x[["imu_lumbar_ax", "imu_lumbar_ay", "imu_lumbar_az"]].to_numpy(float)
        run[s] = run.get(s, 0) + 1
        out.append(m4.rec(s, run[s], sig, lab, 128, "course walk"))
    return out


def load_abc():
    out = []
    for f in sorted(glob.glob(os.path.join(ABC, "SUB*_*.txt"))):
        b = os.path.basename(f)[:-4]
        if b.endswith("standing"):
            continue
        s, r = int(b[3:5]), int(b.split("_")[1])
        x = pd.read_csv(f, sep="\t")
        lab = np.where(x["Freezing event [flag]"].to_numpy() == 1, 2, 1)
        lab = m4.merge_gaps(lab, 128)
        sig = x[["ACC ML [g]", "ACC AP [g]", "ACC SI [g]"]].to_numpy(float)
        out.append(m4.rec(s, r, sig, lab, 128, "turning in place"))
    return out


m4.COHORTS["stanford"] = {"label": "Stanford (external)", "load": load_stanford, "fs": 128, "groups": [[0, 1, 2]]}
m4.COHORTS["abc"] = {"label": "ABC turning in place (external)", "load": load_abc, "fs": 128, "groups": [[0, 1, 2]]}


def describe(c):
    meta, sig, info = m4.build(c)
    ev = m3.Ev(meta, meta["y2"].to_numpy(), np.arange(len(meta)))
    es = ev.es; subj = ev.subj[es]
    return {"cohort": c, "participants": int(meta.subject.nunique()), "participants_with_episodes": int(len(np.unique(subj))),
            "episodes": int(len(es)), "episodes_with_pre_context": int(ev.has_pre.sum()),
            "participants_with_pre_context": int(len(np.unique(subj[ev.has_pre]))),
            "episodes_with_4s_pre": int(((ev.es - ev.ea) >= 8).sum()), "participants_with_4s_pre": int(len(np.unique(subj[(ev.es - ev.ea) >= 8]))),
            "hours": info["hours"], "fog_windows_%": info["fog_windows_%"], "non_fog_minutes": float((meta.y2 == 1).sum() * 0.5 / 60)}


if __name__ == "__main__":
    rows = []
    for c in COH:
        os.makedirs(os.path.join(m4.OUT, c), exist_ok=True)
        rows.append(describe(c)); print(rows[-1], flush=True)
        m4.stage_refs(c)
        m4.stage_refs_align(c)
        m4.stage_gtime_validation(c)
        v = pd.read_csv(os.path.join(m4.OUT, c, "refs_validation.csv"))
        print(v.round(4).to_string(index=False), flush=True)
        print(json.load(open(os.path.join(m4.OUT, c, "refs_primary.json"))), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(m4.OUT, "external_cohort_counts.csv"), index=False)
