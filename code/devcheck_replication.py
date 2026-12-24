import os, sys, glob, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE); sys.path.insert(0, HERE)
ARG = sys.argv[1:]
sys.argv = [sys.argv[0]]
import numpy as np, pandas as pd
import mx3_twente as m3
import mx4_reeval as m4
import mx5_anticipation as mx5

STAN = os.path.join(HERE, "Stanford dataset", "imu-fog-detection-main", "data", "raw", "imus6_subjects7")
ABC = os.path.join(HERE, "ABC turning dataset", "imu", "IMU")
NEW = ("stanford", "abc")
OUTR = os.path.join(HERE, "results_devcheck", "replication")


def load_stanford():
    out, run = [], {}
    for f in sorted(glob.glob(os.path.join(STAN, "*.xlsx"))):
        x = pd.read_excel(f); s = int(x["subject_ID"].iloc[0])
        lab = m4.merge_gaps(np.where(x["freeze_label"].to_numpy() == 1, 2, 1), 128)
        sig = x[["imu_lumbar_ay", "imu_lumbar_ax", "imu_lumbar_az"]].to_numpy(float) * (1000.0 / 9.80665)
        run[s] = run.get(s, 0) + 1
        out.append(m4.rec(s, run[s], sig, lab, 128, "course walk", med="off"))
    return out


def load_abc():
    out = []
    for f in sorted(glob.glob(os.path.join(ABC, "SUB*_*.txt"))):
        b = os.path.basename(f)[:-4]
        if b.endswith("standing"):
            continue
        s, r = int(b[3:5]), int(b.split("_")[1])
        x = pd.read_csv(f, sep="\t")
        lab = m4.merge_gaps(np.where(x["Freezing event [flag]"].to_numpy() == 1, 2, 1), 128)
        sig = x[["ACC AP [g]", "ACC SI [g]", "ACC ML [g]"]].to_numpy(float) * 1000.0
        out.append(m4.rec(s, r, sig, lab, 128, "turning in place", med="on"))
    return out


m4.COHORTS["stanford"] = {"label": "Stanford", "load": load_stanford, "fs": 128, "groups": [[0, 1, 2]]}
m4.COHORTS["abc"] = {"label": "ABC turning in place", "load": load_abc, "fs": 128, "groups": [[0, 1, 2]]}
mx5.LABEL["stanford"], mx5.LABEL["abc"] = "Stanford", "ABC turning in place"


def prep(c):
    meta, sig, info = m4.build(c)
    parts = mx5.cohort_parts(c)
    print(c, info, parts["X"].shape, parts["X_h"].shape, flush=True)
    if not os.path.exists(os.path.join(m4.OUT, c, "refs_primary.json")):
        m4.stage_refs(c)
    if not os.path.exists(os.path.join(m4.OUT, c, "refs_validation_first.csv")):
        m4.stage_refs_align(c)
    if not os.path.exists(os.path.join(m4.OUT, c, "refs_gtime_raw.csv")):
        m4.stage_gtime_validation(c)


def fit(c, seeds):
    import devcheck_learner as dl
    import devcheck_ctl as ctl
    ctl.OLD_TERMS_RAW = False
    parts = mx5.cohort_parts(c)
    for s in seeds:
        t0 = time.time()
        if not os.path.exists(os.path.join(m4.OUT, c, f"runtime_seed{s}.json")):
            m4.stage_primary(c, seeds=(s,))
        if not os.path.exists(os.path.join(mx5.OUT, c, f"metrics_seed{s}.csv")):
            mx5.stage_run(c, [s], parts)
        mx5.stage_budget(c, [s], parts)
        dl.run_cohort(c, [s])
        ctl.base(c, s)
        m4.log(c, f"replication fit seed {s} done ({(time.time() - t0) / 60:.1f} min)")


def infl(c, seeds):
    import devcheck_inflation as di
    for s in seeds:
        di.SEED = s
        di.capped(c, int(os.environ.get("JOBS", "3"))); di.terms(c)


def chance(c, seeds):
    import devcheck_chancecorr as cc
    cc.COH = tuple(cc.COH) + NEW
    for s in seeds:
        cc.compute(c, s)


def summary(seeds):
    import devcheck_chancecorr as cc
    import devcheck_inflation as di
    import devcheck_inflation5 as d5
    from devcheck_ctl import OUTC
    seeds = tuple(seeds); cc.COH = tuple(cc.COH) + NEW; cc.SEEDS = seeds
    pd.set_option("display.width", 250)
    di.REF = tuple(c for c in NEW if all(os.path.exists(os.path.join(OUTC, c, f"seed{s}", "terms_inflation.csv")) for s in seeds))
    per, use, mixed, sup = d5.per_cohort(seeds)
    sup.to_csv(os.path.join(OUTR, "replication_fd_support.csv"), index=False)
    print(sup.round(1).to_string(index=False))
    rows = []
    for k, cl in [(c, [c]) for c in di.REF] + ([("stanford+abc", list(di.REF))] if len(di.REF) > 1 else []):
        full = all(c in use for c in cl)
        pc = per if full else {c: dict(per[c], fd=per[c]["fd"] or per[c]["own"]) for c in cl}
        R = d5.cascade(pc, cl); R = R[R.block == "cumulative"]
        if not full:
            R = R[~R.stage.isin(["Matched FD", "Validated chance reference subtracted (ours)"])]
        for _, r in R.iterrows():
            rows.append({"set": k, "stage": r["stage"], "controller": r["controller"], "est": r["apparent anticipation (% of episodes)"], "lo": r["lo"], "hi": r["hi"],
                         "FoG time under cue (%)": r.get("FoG time under cue (%)"), "FD/h": r.get("FD/h"), "episodes": int(sum(per[c]["ep"].sum() for c in cl)), "seeds": len(seeds)})
    X = pd.DataFrame(rows); X.to_csv(os.path.join(OUTR, "replication_inflation_cascade.csv"), index=False)
    print("cascade cohorts", use, "left the matched stages:", [c for c in di.REF if c not in use], "mixed:", mixed)
    print(X.round(2).to_string(index=False))
    have = [c for c in NEW if all(os.path.exists(os.path.join(cc.OUT, f"{c}_seed{s}.npz")) for s in seeds)]
    rows = []
    for k, cl in [(c, (c,)) for c in have] + ([("stanford+abc", tuple(have))] if len(have) > 1 else []):
        T, _ = cc.terms(cl, "mean"); ep = T["ep"] / 100
        for s in ("H", "D*", "HGB-D", "A"):
            e, lo, hi, p = cc.ci(T[s + "obs"] - T[s + "null"], ep)
            rows.append({"set": k, "quantity": f"{s} - chance", "est": e, "lo": lo, "hi": hi, "p": p, "timely_%": 100 * T[s + "obs"].sum() / T["ep"].sum(),
                         "chance_%": 100 * T[s + "null"].sum() / T["ep"].sum(), "FD/h": T[s + "fd"].sum() / T["hours"].sum(),
                         "participants_with_episodes": len(ep), "episodes": int(T["ep"].sum()), "seeds": len(seeds)})
    Y = pd.DataFrame(rows); Y.to_csv(os.path.join(OUTR, "replication_equal_cueon.csv"), index=False)
    print(Y.round(3).to_string(index=False))


if __name__ == "__main__":
    mode, cs = ARG[0], ARG[1].split(",")
    seeds = [int(x) for x in ARG[2].split(",")] if len(ARG) > 2 else [42, 1, 2, 3, 4]
    os.makedirs(OUTR, exist_ok=True)
    if mode == "summary":
        summary(seeds); sys.exit(0)
    for c in cs:
        assert c in NEW
        {"prep": lambda: prep(c), "fit": lambda: fit(c, seeds), "infl": lambda: infl(c, seeds), "chance": lambda: chance(c, seeds)}[mode]()
