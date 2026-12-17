import os, sys, json, pickle, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
import mx3_twente as m3, mx4_reeval as m4, mx5_anticipation as m5
try:
    import psutil; psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass
OUTD = os.path.join(ROOT, "results_devcheck", "surr10k"); os.makedirs(OUTD, exist_ok=True)
N = 10000; SEED = 42
cohorts = sys.argv[1].split(",") if len(sys.argv) > 1 else ["daphnet", "multimodal", "fogstar", "defog", "tdcsfog"]
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
old4 = pd.read_csv(os.path.join(m4.OUT, "hypotheses_all_cohorts_seed42.csv"))
oldH = pd.read_csv(os.path.join(m5.OUT, "hypotheses_hgb_all_cohorts_seed42.csv"))
oldA = pd.read_csv(os.path.join(m5.OUT, "hypotheses_all_cohorts_seed42.csv"))
for c in cohorts:
    rows = []
    meta = m4.build(c)[0]
    ev = m3.Ev(meta, meta["y2"].to_numpy(), np.arange(len(meta)))
    refs = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    prim = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]
    lab = m5.LABEL[c]
    cue = pickle.load(open(os.path.join(m4.OUT, c, "checkpoints", f"run_F4_pre8_seed{SEED}.pkl"), "rb"))["cues"]["controller"]
    r = prim.get("coverage_%")
    o = old4[(old4.cohort == lab) & (old4.hypothesis == "K1 detection")].iloc[0]
    if r is not None:
        obs, mu, q, p = refs.test(r, cue, N, np.random.default_rng([20261217, SEED, 1]))["coverage_%"]
        rows.append({"cohort": c, "family": "D", "test": "K1 coverage vs chance", "reference": r, "observed": obs, "expected_1000": o.reference_mean,
                     "mean_10000": mu, "p_1000": o.p_raw, "p_10000": p, "check_1000": np.nan})
        log(c, "K1", r, f"p1000 {o.p_raw:.6f} p10000 {p:.6f}")
    o = old4[(old4.cohort == lab) & (old4.hypothesis == "K2 anticipation")].iloc[0]
    rows.append({"cohort": c, "family": "D", "test": "K2 timely vs chance", "reference": prim.get("timely_lead1_%"), "observed": o.observed,
                 "expected_1000": o.reference_mean, "mean_10000": o.reference_mean, "p_1000": o.p_raw, "p_10000": o.p_raw, "check_1000": np.nan})
    rt = prim.get("timely_lead1_%")
    subs = np.unique(meta["subject"].to_numpy())
    ck = os.path.join(m5.OUT, c, "checkpoints")
    folds = [pickle.load(open(os.path.join(ck, f"budget3_seed{SEED}_{s}.pkl"), "rb")) for s in subs]
    for x, fam, h, old, g1 in ((m5.H_, "H", "H1 HGB vs chance", oldH, lambda: np.random.default_rng(20261214)),
                               (m5.A_, "A", "A1 vs chance", oldA, lambda: np.random.default_rng(SEED + 7000))):
        o = old[(old.cohort == lab) & (old.hypothesis == h)]
        if not len(o) or rt is None:
            continue
        o = o.iloc[0]
        cu = np.zeros(ev.n, bool)
        for fo in folds:
            cu[fo["test_idx"]] = fo["cues"][("burden", x, "primary")]
        obs1, mu1, _, p1 = refs.test(rt, cu, 1000, g1())["timely_lead1_%"]
        obs, mu, q, p = refs.test(rt, cu, N, np.random.default_rng([20261217, SEED, 2 if fam == "H" else 3]))["timely_lead1_%"]
        rows.append({"cohort": c, "family": fam, "test": h, "reference": rt, "observed": obs, "expected_1000": o.reference_mean, "mean_10000": mu,
                     "p_1000": o.p_raw, "p_10000": p, "check_1000": p1 if abs(mu1 - o.reference_mean) < 1e-9 and abs(obs1 - o.observed) < 1e-9 else -p1})
        log(c, h, rt, f"check {p1:.6f} vs stored {o.p_raw:.6f} (mean {mu1:.4f} vs {o.reference_mean:.4f}); p10000 {p:.6f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUTD, f"{c}_seed{SEED}.csv"), index=False)
log("done")
