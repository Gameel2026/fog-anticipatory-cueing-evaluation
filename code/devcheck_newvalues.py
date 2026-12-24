import os, sys, json, time
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication as dr
from devcheck_newref import Pseudo, VAR, At, activity, element, credit, triggers, RULES
import devcheck_inflation as di
import mx_burden as mb
from devcheck_ctl import m3, cohort_meta, full_ev, load_cues, cue_path, OUTC, Parallel, delayed
from devcheck_episodes import weights
from devcheck_onset import shifted_labels
import devcheck_fixgap as fg

OUT = os.path.join("results_devcheck", "newref"); COH = ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc", "twente"); SEEDS = (42, 1, 2, 3, 4)
SHORT = {**di.CTL}; EXTRA = ["Start-sustain", "Hybrid (H + HGB-D)", "Selected hybrid", "Hybrid mean", "Hybrid max", "H with off-delay", "Fusion (mean or max)", "H-soft", "HGB-D-soft", "H-wide", "Stacked H + HGB-D", "Stacked H + HGB-D (Pre-FoG = FoG weight)", "G23 anticipation model", "G23 detection model", "GB23D anticipation model", "GB23D detection model", "GB anticipation model", "GB detection model", "RFF anticipation model", "RFF detection model", "D* window features only"]
CHOSEN = json.load(open(os.path.join(OUT, "chosen.json")))["reference"]


def ref_of(c, meta, ev):
    return Pseudo(ev, element(meta), act=activity(c, meta), **VAR[CHOSEN])


def mixed(q, x0):
    ks = [k for k in q if k[0] == "burden"]; i, j, w = weights([q[k].mean() for k in ks], x0); return [(ks[i], 1 - w), (ks[j], w)]


def base(c):
    fs = [os.path.join(OUT, "cues", f"{c}_seed{s}.npz") for s in SEEDS]
    if all(os.path.exists(f) for f in fs):
        return
    os.makedirs(os.path.join(OUT, "cues"), exist_ok=True); meta = cohort_meta(c); ev = full_ev(meta); P = ref_of(c, meta, ev); t0 = time.time()
    for sd, f in zip(SEEDS, fs):
        if os.path.exists(f) or not os.path.exists(cue_path(c, sd, next(iter(SHORT)))):
            continue
        out = {"ok": P.ok, "tier": P.tier}
        for n in list(SHORT) + EXTRA:
            if not os.path.exists(cue_path(c, sd, n)):
                continue
            q = load_cues(c, sd, n); cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0]) if c != "twente" or os.path.exists(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv")) else None
            if cs is not None and ("burden", "0.10") in q:
                for tag, x0 in (("eq", cs), ("ten", 0.10)):
                    m = mixed(q, x0); out[f"{n}|mix|{tag}|keys"], out[f"{n}|mix|{tag}|w"] = np.array([k[1] for k, _ in m]), np.array([w for _, w in m])
            for (v, k), cue in q.items():
                S = P.score(np.asarray(cue, bool))
                for u in RULES:
                    o, z = S[u]; out[f"{n}|{v}|{k}|{u}|obs"], out[f"{n}|{v}|{k}|{u}|null"] = o.astype(np.float32), np.where(P.ok, z, o).astype(np.float32)
        np.savez_compressed(f, **out); print(c, sd, f"{time.time() - t0:.0f} s", flush=True)


def shifts(c, d):
    f = os.path.join(OUT, "shift", f"{c}_d{d}.npz")
    if os.path.exists(f):
        return
    os.makedirs(os.path.dirname(f), exist_ok=True); meta = cohort_meta(c); ev = m3.Ev(meta, shifted_labels(meta, d), np.arange(len(meta))); P = ref_of(c, meta, ev); out = {}
    for sd in SEEDS:
        cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
        for n, s in SHORT.items():
            q = load_cues(c, sd, n); o = z = 0.0
            for k, w in mixed(q, cs):
                S = P.score(np.asarray(q[k], bool), ("timely",))["timely"]; o = o + w * S[0]; z = z + w * np.where(P.ok, S[1], S[0])
            out[f"{sd}|{s}|obs"], out[f"{sd}|{s}|null"] = o, z
    np.savez(f, **out)


def gaps(c):
    f = os.path.join(OUT, "gap", f"{c}.npz")
    if os.path.exists(f):
        return
    os.makedirs(os.path.dirname(f), exist_ok=True); meta = cohort_meta(c); ev = full_ev(meta); P = ref_of(c, meta, ev); out = {}
    for a in (P.at, P.ctrl):
        b = a.es[:, None] - 1 - np.arange(m3.PRE_W + 6)[None, :]; a.back = np.where(b >= a.ea[:, None], b, -1)
    fl = lambda a, v, g: fg.onset_flags(a, np.where(a.back >= 0, v[np.maximum(a.back, 0)], False), g).astype(float)
    for sd in SEEDS:
        cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
        for n, s in SHORT.items():
            q = load_cues(c, sd, n)
            for g, gw in fg.GAPS.items():
                o = z = 0.0
                for k, w in mixed(q, cs):
                    v = np.asarray(q[k], bool); x = fl(P.at, v, gw); o = o + w * x; z = z + w * np.where(P.ok, P.chance(fl(P.ctrl, v, gw)), x)
                out[f"{sd}|{s}|{g}|obs"], out[f"{sd}|{s}|{g}|null"] = o, z
    np.savez(f, **out)


if __name__ == "__main__":
    json.dump(SHORT, open(os.path.join(OUT, "names.json"), "w"))
    J = [delayed(base)(c) for c in COH] + [delayed(shifts)(c, d) for c in COH[:7] for d in (-2, -1, 0, 1, 2)] + [delayed(gaps)(c) for c in COH[:7]]
    Parallel(n_jobs=int(AR[0]))(J); print("done")
