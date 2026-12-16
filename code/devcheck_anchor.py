import os, sys, pickle
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from devcheck_ctl import m3, mx5, mb, HD, H_, D_, A_, OUTC, LM, COHORTS, cohort_meta, full_ev, load_cues

SEED, TOL = 42, 4
NAMES = {D_: "D*", HD: "HGB-D", A_: "A", H_: "H"}


def score_files(c, s):
    ck = os.path.join(mx5.OUT, c, "checkpoints")
    dpk = os.path.join(m3.CK, f"fold_AG4_pre8_seed{SEED}_{s}.pkl") if c == "twente" else os.path.join(mx5.m4.OUT, c, "checkpoints", f"fold_F4_pre8_seed{SEED}_{s}.pkl")
    return {A_: os.path.join(ck, f"fold_seed{SEED}_{s}.pkl"), H_: os.path.join(ck, f"hgb_seed{SEED}_{s}.pkl"),
            HD: os.path.join(LM, c, f"seed{SEED}", f"hgbdet_{s}.pkl"), D_: dpk}


def tol_zone(ev):
    seg = np.cumsum(ev.first)
    z = np.zeros(ev.n, int)
    for s, e in zip(ev.es, ev.ee):
        a, b = s, e
        while a > s - TOL and a > 0 and seg[a - 1] == seg[s]:
            a -= 1
        while b < e + TOL and b < ev.n and seg[b] == seg[s]:
            b += 1
        z[a] += 1
        if b < ev.n:
            z[b] -= 1
    return np.cumsum(z) > 0, seg


def conventional(ev, cue, zone):
    seg = np.cumsum(ev.first)
    det = []
    for s, e in zip(ev.es, ev.ee):
        a, b = max(s - TOL, 0), min(e + TOL, ev.n)
        m = np.arange(a, b); m = m[seg[m] == seg[s]]
        det.append(cue[m].any())
    d = ev.deliveries(cue, mb.GAP_W)
    start = d & ~(np.r_[False, d[:-1]] & ~ev.first)
    rid = np.cumsum(start) * d
    nr = int(start.sum())
    hit = np.bincount(rid[d], weights=zone[d].astype(float), minlength=nr + 1)[1:] > 0
    fa = int((~hit).sum())
    return np.array(det), fa


def run(c):
    meta = cohort_meta(c); y2 = meta["y2"].to_numpy(); y4 = m3.relabel(meta, y2)
    ev = full_ev(meta); zone, _ = tol_zone(ev)
    subs = np.unique(meta["subject"]); hours = ev.n * 0.5 / 3600
    rows = []
    for name, short in NAMES.items():
        sc = np.full(len(meta), np.nan)
        for s in subs:
            r = pickle.load(open(score_files(c, s)[name], "rb"))
            sc[r["test_idx"]] = r["test_score"]
        ok = ~np.isnan(sc)
        fog = ok & np.isin(y2, (1, 2)); pre = ok & np.isin(y4, (0, 1)) & (y2 == 1)
        auc_f = roc_auc_score(y2[fog] == 2, sc[fog])
        auc_p = roc_auc_score(y4[pre] == 1, sc[pre])
        auc_pp = []
        for s in subs:
            m = pre & (meta["subject"].to_numpy() == s)
            if 0 < (y4[m] == 1).sum() < m.sum():
                auc_pp.append(roc_auc_score(y4[m] == 1, sc[m]))
        cue = load_cues(c, SEED, name)[("burden", "primary")]
        det, fa = conventional(ev, cue, zone)
        rows.append({"cohort": c, "controller": short, "window AUC, FoG vs non-FoG": auc_f, "window AUC, pre-FoG (4 s) vs walking": auc_p,
                     "median per-patient pre-FoG AUC": np.median(auc_pp), "episodes": len(det), "episode sensitivity, +/-2 s (%)": 100 * det.mean(),
                     "false alarms per hour": fa / hours, "cue-on (%)": 100 * cue.mean(), "hours": hours, "scored windows": int(ok.sum())})
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    cs = sys.argv[1].split(",") if len(sys.argv) > 1 else COHORTS
    R = pd.DataFrame([r for c in cs for r in run(c)])
    out = os.path.join(OUTC, "conventional_anchor_seed42.csv")
    if os.path.exists(out) and len(cs) < len(COHORTS):
        R = pd.concat([pd.read_csv(out).query("cohort not in @cs"), R], ignore_index=True)
    R.to_csv(out, index=False)
    pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))
