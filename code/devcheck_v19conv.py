import os, sys
AR = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_anchor as an
from devcheck_ctl import cohort_meta, full_ev, m3, Parallel, delayed

O = os.path.join("results_devcheck", "v19"); C = ("twente", "tdcsfog", "defog", "fogstar", "multimodal", "daphnet", "stanford", "abc")


def desc(c):
    meta = cohort_meta(c); y = meta["y2"].to_numpy(); ev = full_ev(meta); L = (ev.ee - ev.es) * 0.5; seg = np.cumsum(ev.first); z = np.zeros(ev.n + 1, int)
    for s, e in zip(ev.es, ev.ee):
        a, b = s, e
        while a > max(s - 8, 0) and seg[a - 1] == seg[s]:
            a -= 1
        while b < min(e + 6, ev.n) and seg[b] == seg[s]:
            b += 1
        z[a] += 1; z[b] -= 1
    return {"cohort": c, "participants": meta["subject"].nunique(), "with episodes": len(set(ev.subj[ev.es])), "hours": ev.n / 7200, "episodes": len(ev.es), "FoG %": 100 * (y == 2).mean(), "zone %": 100 * (np.cumsum(z)[:-1] > 0).mean(), "q1": np.percentile(L, 25), "median": np.median(L), "q3": np.percentile(L, 75), "y2 values": str(np.unique(y))}


if __name__ == "__main__":
    A = Parallel(n_jobs=4)([delayed(desc)(c) for c in C]); B = Parallel(n_jobs=2)([delayed(an.run)(c) for c in ("stanford", "abc")])
    A = pd.DataFrame(A); A.to_csv(os.path.join(O, "cohort_description.csv"), index=False); B = pd.DataFrame([x for r in B for x in r]); B.to_csv(os.path.join(O, "conventional_two_further.csv"), index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(A.round(1).to_string(index=False)); print(B.iloc[:, :9].round(3).to_string(index=False)); print(B.iloc[:, 9:].round(3).to_string(index=False))
