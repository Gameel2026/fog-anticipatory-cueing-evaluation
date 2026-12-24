import os, sys, json, re, runpy
import numpy as np, pandas as pd
ROOT = "results_devcheck"; NEW = os.path.join(ROOT, "newref"); TAB = os.path.join(NEW, "tables"); os.makedirs(TAB, exist_ok=True)
SCRIPT = sys.argv[1]; sys.argv = sys.argv[1:]
NAMES = {v: k for k, v in json.load(open(os.path.join(NEW, "names.json"))).items()}
NAMES.update({"Selected hybrid": "Selected hybrid", "Fusion": "Fusion (mean or max)", "Start-sustain": "Start-sustain", "H with off-delay": "H with off-delay", "Hybrid (H + HGB-D)": "Hybrid (H + HGB-D)", "Hybrid mean": "Hybrid mean", "Hybrid max": "Hybrid max", "H-soft": "H-soft", "HGB-D-soft": "HGB-D-soft", "H-wide": "H-wide", "Stacked": "Stacked H + HGB-D", "Stacked (equal weight)": "Stacked H + HGB-D (Pre-FoG = FoG weight)",
              "G23-D": "G23 detection model", "G23-A": "G23 anticipation model", "GB-base-D": "GB detection model", "GB-base-A": "GB anticipation model", "GB-23det-D": "GB23D detection model", "GB-23det-A": "GB23D anticipation model", "RF-full-D": "RFF detection model", "RF-full-A": "RFF anticipation model"})
LOAD, READ, WRITE = np.load, pd.read_csv, pd.DataFrame.to_csv; BASE, ODD, WRITTEN = {}, [], {}


class Box(dict):
    files = property(lambda s: list(s.keys()))

    def __enter__(s):
        return s

    def __exit__(s, *a):
        return False

    def close(s):
        pass


def cues(c, sd):
    if (c, sd) not in BASE:
        BASE[c, sd] = LOAD(os.path.join(NEW, "cues", f"{c}_seed{sd}.npz"))
    return BASE[c, sd]


def at(c, sd, s, tag, what, rule="timely"):
    z = cues(c, sd); n = NAMES[s]
    if tag in ("eq", "ten"):
        return sum(w * z[f"{n}|burden|{k}|{rule}|{what}"].astype(float) for k, w in zip(z[f"{n}|mix|{tag}|keys"], z[f"{n}|mix|{tag}|w"]))
    return z[f"{n}|burden|{tag}|{rule}|{what}"].astype(float)


def same(a, b, w):
    if not np.allclose(a, b, atol=1e-4):
        ODD.append(w); raise AssertionError(f"observed terms differ: {w}")


def load(f, *a, **k):
    p = os.path.normpath(str(f)).replace("\\", "/"); m = re.search(r"results_devcheck/(.+)/([a-z]+)_seed(\d+)(?:_d(-?\d+))?\.npz$", p)
    if not m or "/newref/" in p:
        return LOAD(f, *a, **k)
    d, c, sd = m.group(1), m.group(2), int(m.group(3)); z = LOAD(f, allow_pickle=True); o = Box({q: z[q] for q in z.files})
    pairs = [q[:-5] for q in o if q.endswith("|null")]
    if d in ("chancecorr", "g23/chancecorr") or d.startswith("ablate/chancecorr"):
        for q in pairs:
            same(o[q + "|obs"], at(c, sd, q, "eq", "obs"), (p, q)); o[q + "|null"] = at(c, sd, q, "eq", "null")
    elif d == "frontier":
        for q in pairs:
            s, key = q.rsplit("|", 1); same(o[q + "|obs"], at(c, sd, s, key, "obs"), (p, q)); o[q + "|null"] = at(c, sd, s, key, "null")
    elif d == "fixgap":
        g = LOAD(os.path.join(NEW, "gap", f"{c}.npz"))
        for q in pairs:
            s, tag, gap = q.split("|")
            if tag == "eq":
                same(o[q + "|obs"], g[f"{sd}|{s}|{gap}|obs"], (p, q)); o[q + "|null"] = g[f"{sd}|{s}|{gap}|null"]
            elif gap == "2 s":
                same(o[q + "|obs"], at(c, sd, s, "0.10", "obs"), (p, q)); o[q + "|null"] = at(c, sd, s, "0.10", "null")
    elif d == "onsetchance":
        g = LOAD(os.path.join(NEW, "shift", f"{c}_d{m.group(4)}.npz"))
        for q in pairs:
            same(o[q + "|obs"], g[f"{sd}|{q}|obs"], (p, q)); o[q + "|null"] = g[f"{sd}|{q}|null"]
    elif d == "patient_units":
        e = LOAD(os.path.join(ROOT, "chancecorr", f"{c}_seed{sd}.npz"), allow_pickle=True)["esi"]; ns = len(o["hours"])
        for q in pairs:
            pt, s = q.split("|"); t = {"equal": "eq", "ten": "ten"}[pt]; per = lambda x: np.bincount(e, weights=x, minlength=ns); same(o[q + "|obs"], per(at(c, sd, s, t, "obs")), (p, q)); o[q + "|null"] = per(at(c, sd, s, t, "null"))
    elif pairs:
        raise RuntimeError(f"unmapped file {p}")
    return o


def read(f, *a, **k):
    p = os.path.normpath(str(f)).replace("\\", "/")
    if p in WRITTEN:
        return READ(WRITTEN[p], *a, **k)
    T = READ(f, *a, **k); m = re.search(r"controllers/([a-z]+)/seed(\d+)/terms_inflation\.csv$", p)
    if m:
        c, sd = m.group(1), int(m.group(2)); z = cues(c, sd); e = LOAD(os.path.join(ROOT, "chancecorr", f"{c}_seed{sd}.npz"), allow_pickle=True)["esi"]; T = T[~T.controller.str.contains("capped")].copy()
        for (n, v, key), g in T.groupby(["controller", "variant", "key"], sort=False):
            for u, col, nul in (("timely", "timely_lead1", "null_lead1"), ("single runs", "timely_raw", "null_raw")):
                per = lambda w: np.bincount(e, weights=z[f"{n}|{v}|{key}|{u}|{w}"].astype(float), minlength=len(g)); same(g[col].to_numpy(), per("obs"), (p, n, v, key, u)); T.loc[g.index, nul] = per("null")
    if p.endswith("published_rules/scores_by_participant.csv"):
        import mx_burden as mb
        from devcheck_ctl import cohort_meta, full_ev
        E = {}
        for (c, sd, s, u), g in T.groupby(["cohort", "seed", "controller", "rule"], sort=False):
            if c not in E:
                ev = full_ev(cohort_meta(c)); E[c] = np.searchsorted(np.unique(ev.subj), ev.subj[ev.es])
            z = cues(c, sd); per = lambda w: np.bincount(E[c], weights=z[f"{NAMES[s]}|burden|primary|{u}|{w}"].astype(float), minlength=len(g)); same(g.credited.to_numpy(), per("obs"), (c, sd, s, u)); T.loc[g.index, "chance"] = per("null")
        T["reference"] = "control times"; T["p"] = np.nan
    return T


def write(self, f=None, *a, **k):
    if f is None or "newref" in str(f):
        return WRITE(self, f, *a, **k)
    p = os.path.normpath(str(f)).replace("\\", "/"); q = p.split("results_devcheck/")[-1].replace("/", "__"); WRITTEN[p] = os.path.join(TAB, q); return WRITE(self, WRITTEN[p], *a, **k)


np.load, pd.read_csv, pd.DataFrame.to_csv = load, read, write
sys.path.insert(0, os.getcwd()); pd.set_option("display.width", 250)
runpy.run_path(SCRIPT, run_name="__main__"); print("\nobserved terms identical in every replaced file" if not ODD else ODD)
