import os, sys, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, scipy.sparse as sp
import devcheck_refit as rf
import mx_burden as mb
from devcheck_newref import credit, triggers
from devcheck_ctl import m3, load_cues, cohort_meta, Parallel, delayed
OUT = rf.OUT; START = "0"


def lead(a, v, lo, hi):
    b = np.where(a.back >= 0, v[np.maximum(a.back, 0)], False); p, s, w = m3.onset_state(a, b); return (p & w & (s >= lo) & (s <= hi)).astype(float)


def firsttrig(ev, at, x, t):
    d = ev.deliveries(x, mb.GAP_W); i = np.arange(ev.n); st = np.maximum.accumulate(np.where(d & (~np.r_[False, d[:-1]] | ev.first), i, 0)); pt = np.maximum.accumulate(np.where(t, i, -1)); pv = np.r_[-1, pt[:-1]]; first = t & (pv < st); return credit(ev, at, x, "three_windows_6s", first).astype(float)


def run(c):
    f = os.path.join(OUT, f"{c}_subset.npz")
    if os.path.exists(f):
        return
    R, ev = rf.make(c); K = R.const(); out = {"A": K["A"], "pc": K["pc"]}; med = cohort_meta(c); ft = ev.ftype[ev.es].astype(str); n = len(ev.es); sub = {"all": np.ones(n, bool)}
    if c in ("tdcsfog", "defog"):
        m = med["med"].to_numpy(); both = {s for s in ev.subjects if {0, 1} <= set(m[ev.subj == s])}; eb = np.isin(ev.subj[ev.es], list(both)); sub.update({"OFF": (m[ev.es] == 0) & eb, "ON": (m[ev.es] == 1) & eb})
    if c == "tdcsfog":
        print(sorted(set(ft))); sub["start hesitation"] = (ft == START)
    G = {k: sp.csr_matrix((v.astype(float), (R.e, np.arange(n))), shape=(R.ns, n)) for k, v in sub.items()}
    for k, g in G.items():
        out[f"H|{k}"], out[f"ep|{k}"] = np.asarray(g @ R.h), np.asarray(g.sum(1)).ravel()
    for sd in rf.SEEDS:
        for nm, s in rf.SHORT.items():
            q = load_cues(c, sd, nm); x = np.asarray(q["burden", "primary"], bool); t = triggers(ev, x); out[f"{sd}|{s}|first trigger|all"] = R.parts(firsttrig(ev, R.p.ctrl, x, t), firsttrig(ev, R.p.at, x, t))
            for key, w in rf.nv.mixed(q, rf.cstar(c, sd)):
                x = np.asarray(q[key], bool)
                for lab, lo, hi in (("1-2 s", 2, 4), ("2.5-4 s", 5, 8)):
                    k = f"{sd}|{s}|{lab}|all"; out[k] = out.get(k, 0) + w * R.parts(lead(R.p.ctrl, x, lo, hi), lead(R.p.at, x, lo, hi))
                for g in list(G)[1:]:
                    k = f"{sd}|{s}|timely|{g}"; out[k] = out.get(k, 0) + w * R.parts(credit(ev, R.p.ctrl, x, "timely").astype(float), credit(ev, R.p.at, x, "timely").astype(float), G[g])
    np.savez(f, **out); print(c, {k: int(v.sum()) for k, v in sub.items()}, flush=True)


if __name__ == "__main__":
    Parallel(n_jobs=int(AR[0]))(delayed(run)(c) for c in rf.COH)
