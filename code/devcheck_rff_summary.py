import os, sys
COHS = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("tdcsfog", "daphnet", "multimodal")
import numpy as np, pandas as pd
import devcheck_ablate_summary as su
import devcheck_ablate as ab
from devcheck_ctl import OUTC

for nm, lab in zip(ab.names("RFF"), ab.LABEL["RFF"]):
    su.CUE[lab] = (nm, os.path.join(ab.OUTB, "chancecorr", "RFF"))
CELLS = {"D": {"rf23": "D*", "rffull": "RF-full-D", "gb23": "G23-D", "gbfull": "HGB-D"}, "A": {"rf23": "A", "rffull": "RF-full-A", "gb23": "G23-A", "gbfull": "H"}}
COMBOS = [("feature set, random forest", {"rffull": 1, "rf23": -1}), ("feature set, gradient boosting", {"gbfull": 1, "gb23": -1}),
          ("learner, 23 features", {"gb23": 1, "rf23": -1}), ("learner, full feature set", {"gbfull": 1, "rffull": -1}),
          ("main effect, feature set", {"rffull": .5, "rf23": -.5, "gbfull": .5, "gb23": -.5}), ("main effect, learner", {"gb23": .5, "rf23": -.5, "gbfull": .5, "rffull": -.5}),
          ("interaction", {"gbfull": 1, "gb23": -1, "rffull": -1, "rf23": 1}), ("configuration, total", {"gbfull": 1, "rf23": -1})]


def table(seeds, cells_used):
    su.COHS, su.SEEDS, su.cc.SEEDS = COHS, seeds, seeds
    full = dict(su.CUE)
    for k in [k for k in su.CUE if k not in cells_used]:
        del su.CUE[k]
    for k in ("D*", "HGB-D", "H", "A"):
        su.CUE.setdefault(k, full[k])
    M = su.per_cohort(); ex, ep = su.above(COHS); rows = []; rng = np.random.default_rng(2026)
    fd = {k: np.concatenate([M[c][k][0] for c in COHS]) for k in su.CUE}; fog = {k: np.concatenate([M[c][k][1] for c in COHS]) for k in su.CUE}
    fw = np.concatenate([M[c]["fogw"] for c in COHS]); hrs = np.concatenate([M[c]["hours"] for c in COHS]); n = len(fw); B = [rng.integers(0, n, n) for _ in range(2000)]
    su.CUE.clear(); su.CUE.update(full)
    for tgt, cells in CELLS.items():
        t0 = {"target": "detection" if tgt == "D" else "pre-FoG", "seeds": "+".join(map(str, seeds)), "cohorts": "+".join(COHS)}
        for k, lab in cells.items():
            if lab in fd:
                a = su.cc.ci(ex[lab], ep)
                rows.append({**t0, "step": f"level: {k}", "measure": "above chance, %", "est": a[0], "lo": a[1], "hi": a[2], "FD per h": fd[lab].sum() / hrs.sum(), "FoG time %": 100 * fog[lab].sum() / fw.sum()})
        for lab, w in COMBOS:
            if any(cells[k] not in fd for k in w):
                continue
            r = su.bc.bca(lambda b, w=w: float(np.exp(sum(wt * np.log(max(fd[cells[k]][b].sum(), 1e-9)) for k, wt in w.items()))), B, n)
            g = su.cc.ci(sum(wt * fog[cells[k]] for k, wt in w.items()), fw / 100); t = su.cc.ci(sum(wt * ex[cells[k]] for k, wt in w.items()), ep)
            for m, v in (("false-delivery ratio (BCa)", (r[0], r[3], r[4])), ("FoG time under the cue, pp", g), ("timely starts above chance, pp", t)):
                rows.append({**t0, "step": lab, "measure": m, "est": v[0], "lo": v[1], "hi": v[2]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    known = [x for c in CELLS.values() for x in c.values() if not x.startswith("RF-full")]
    R = pd.concat([table((42,), known + ["RF-full-D", "RF-full-A"]), table((42, 1, 2, 3, 4), known)], ignore_index=True)
    R.to_csv(os.path.join(OUTC, f"rf_full_factorial_{'pooled3' if len(COHS) == 3 else '_'.join(COHS)}.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(R.drop(columns="cohorts").round(2).to_string(index=False))
