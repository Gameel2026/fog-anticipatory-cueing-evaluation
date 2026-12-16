import os, sys, time, hashlib, platform
os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np
import mx3_twente as m3
import mx4_reeval as m4
import mx5_anticipation as mx5
import devcheck_learner as dl

C = "defog"
Y_SHA = "e200da2c22af730c"


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(ROOT, f"defog_refit_log_{platform.node()}.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def check():
    p = os.path.join(m4.OUT, C, "checkpoints")
    assert all(os.path.exists(os.path.join(p, f)) for f in ("cohort.pkl", "features_F4.npy", "features_DET.npy")), "cohort or feature files are missing in results_mx4\\defog\\checkpoints"
    meta, sig, info = m4.build(C)
    assert hashlib.sha256(meta["y2"].to_numpy().astype(np.int8).tobytes()).hexdigest()[:16] == Y_SHA, "old defog labels found; use the corrected cohort.pkl"
    assert not m3.SELECT_MERGED
    return meta, sig


def seed_fit(seed, parts):
    t = time.time()
    m4.run(C, parts["meta"], parts["sig"], seed, with_fi=seed == m4.PRIMARY_SEED)
    log(f"seed {seed}: D done, {(time.time() - t) / 60:.0f} min"); t = time.time()
    mx5.run_seed(C, parts, seed)
    log(f"seed {seed}: A and H done, {(time.time() - t) / 60:.0f} min"); t = time.time()
    u = np.random.default_rng(20261210).random(len(parts["meta"]))
    for s in np.unique(parts["meta"]["subject"]):
        mx5.budget_fold(C, parts, seed, s, u)
    log(f"seed {seed}: controllers done, {(time.time() - t) / 60:.0f} min"); t = time.time()
    dl.run_cohort(C, [seed])
    log(f"seed {seed}: HGB-D done, {(time.time() - t) / 60:.0f} min")


def secondary(meta, sig):
    for nm, k in (("window features only", {"rep": "F05"}), ("Pre-FoG 2 s", {"pre_w": 4}), ("Pre-FoG 6 s", {"pre_w": 12})):
        t = time.time()
        m4.run(C, meta, sig, m4.PRIMARY_SEED, with_single=False, **k)
        log(f"secondary, {nm}: done, {(time.time() - t) / 60:.0f} min")


if __name__ == "__main__":
    meta, sig = check()
    log(f"start {ARGS} on {platform.node()}, numpy {np.__version__}")
    if ARGS[0] == "check":
        log("check passed")
    elif ARGS[0] == "secondary":
        secondary(meta, sig)
    else:
        parts = mx5.cohort_parts(C)
        for sd in (int(x) for x in ARGS[0].split(",")):
            seed_fit(sd, parts)
    log(f"finished {ARGS}")
