import os, sys, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np
import devcheck_refit as rf
import mx_burden as mb
from devcheck_newref import credit, triggers, Z1
from devcheck_ctl import m3, load_cues, Parallel, delayed
OUT = rf.OUT; CATS = ("timely", "released", "early start", "already on")


def cats(ev, at, cue, rule, trig, st):
    hot = trig if rule == "three_windows_6s" else cue; lo, hi = np.maximum(at.ea, at.pe), at.es - 2; z = np.maximum(at.es - (Z1 if rule == "three_windows_6s" else 5), lo)
    last = np.maximum.accumulate(np.where(hot, np.arange(ev.n), -1)); w = last[np.maximum(hi, 0)]; cr = (hi >= z) & (w >= z); s = st[np.maximum(w, 0)]; L = at.es - s; fresh = s >= at.pe; t = credit(ev, at, cue, "timely").astype(bool)
    a = cr & t; new = cr & ~t & fresh & (L <= 8); early = cr & ~t & fresh & (L > 8) & (L <= Z1); return {"all": cr, "timely": a, "released": new, "early start": early, "already on": cr & ~t & ~new & ~early}


def run(c):
    f = os.path.join(OUT, f"{c}_where.npz")
    if os.path.exists(f):
        return
    R, ev = rf.make(c); out = R.const(); t0 = time.time(); nt = {}
    for sd in rf.SEEDS:
        for n, s in rf.SHORT.items():
            q = load_cues(c, sd, n); pts = {"own": [(("burden", "primary"), 1.0)], "eq": rf.nv.mixed(q, rf.cstar(c, sd))}
            for p, mix in pts.items():
                for k, wt in mix:
                    x = np.asarray(q[k], bool); t = triggers(ev, x); d = ev.deliveries(x, mb.GAP_W); b = d & (~np.r_[False, d[:-1]] | ev.first); st = np.maximum.accumulate(np.where(b, np.arange(ev.n), 0))
                    for u in ("three_windows_6s", "single_window_2s"):
                        A, B = cats(ev, R.p.at, x, u, t, st), cats(ev, R.p.ctrl, x, u, t, st); assert (A["all"] == credit(ev, R.p.at, x, u, t).astype(bool)).all() and (B["all"] == credit(ev, R.p.ctrl, x, u, t).astype(bool)).all()
                        for g in A:
                            key = f"{sd}|{s}|{p}|{u}|{g}"; out[key] = out.get(key, 0) + wt * R.parts(B[g].astype(float), A[g].astype(float))
    np.savez(f, **out); print(c, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    Parallel(n_jobs=int(AR[0]))(delayed(run)(c) for c in rf.COH)
