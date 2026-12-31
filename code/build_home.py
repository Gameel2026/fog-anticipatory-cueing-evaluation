"""Home cohort with the official event list: credited episodes, matched moments and burden for every check, for the seeds whose cues exist. Usage: build_home.py seeds jobs
Seeds that are not finished yet are filled with seed 42, so that the five-seed scripts run unchanged; PROVISIONAL.txt lists them."""
import sys; SD, J = tuple(int(x) for x in sys.argv[1].split(",")), int(sys.argv[2]); sys.argv = ["x", "none"]
import os, shutil, time, numpy as np
import devcheck_newvalues as nv, devcheck_refit as rf, devcheck_subset as sb, devcheck_where as wh
from devcheck_ctl import Parallel, delayed
C = "defog"; ALL = (42, 1, 2, 3, 4); R = "results_devcheck"
def job(k, d=0):
    nv.SEEDS = rf.SEEDS = SD; t = time.time()
    if k == "base": nv.base(C); rf.base(C)
    elif k == "shift": rf.shifts(C, d)
    elif k == "gap": rf.gaps(C)
    elif k == "subset": sb.run(C)
    elif k == "where": wh.run(C)
    print(k, d, round(time.time() - t), "s", flush=True)
if __name__ == "__main__":
    Parallel(n_jobs=J)([delayed(job)("base"), delayed(job)("gap"), delayed(job)("subset"), delayed(job)("where")] + [delayed(job)("shift", d) for d in (-2, -1, 0, 1, 2)])
    miss = [s for s in ALL if s not in SD]; open(os.path.join(R, "PROVISIONAL.txt"), "w").write("home seeds present %s, filled with seed 42: %s" % (SD, miss))
    for s in miss:
        for a in ("newref/cues/defog_seed%d.npz", "newref/refit/defog_seed%d.npz", "v20/cues/defog_seed%d.pkl", "v20/parts/defog_seed%d.npz", "v21/parts/defog_seed%d_x8.npz", "v21/parts/defog_seed%d_x20.npz"): shutil.copyfile(os.path.join(R, a % 42), os.path.join(R, a % s))
        shutil.copytree(os.path.join(R, "controllers", C, "seed42"), os.path.join(R, "controllers", C, "seed%d" % s), dirs_exist_ok=True)
    for f in ["gap", "subset", "where"] + ["shift%d" % d for d in (-2, -1, 0, 1, 2)]:
        p = os.path.join(R, "newref", "refit", "defog_%s.npz" % f); z = dict(np.load(p)); z.update({"%d|%s" % (s, k[3:]): v for s in miss for k, v in list(z.items()) if k.startswith("42|")}); np.savez(p, **z)
    print("done")
