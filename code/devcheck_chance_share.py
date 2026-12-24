import sys, time
C = sys.argv[1]; sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import devcheck_replication
from devcheck_newref import Pseudo, VAR, activity, element
from devcheck_ctl import cohort_meta, full_ev, load_cues, D_, H_
import chance_share as cs
m = cohort_meta(C); ev = full_ev(m); P = Pseudo(ev, element(m), act=activity(C, m), **VAR["D3"]); t = time.time()
seg = pd.Series(ev.sid); R = cs.ChanceReference(ev.subj, seg, ev.fog, element(m), activity(C, m)); assert np.array_equal(R.rec.onsets, ev.es)
w = 0.0
for n in (D_, H_):
    q = load_cues(C, 42, n)
    for k in (("burden", "primary"), ("burden", "0.10")):
        a, b = P.score(np.asarray(q[k], bool)), R.score(q[k])
        for x, y in zip(("timely", "single runs", "three_windows_6s", "single_window_2s"), cs.RULES):
            assert np.array_equal(a[x][0], b[y][0]), (n, k, x); w = max(w, np.abs(np.where(P.ok, a[x][1], a[x][0]) - b[y][1]).max())
print(C, "onsets", len(ev.es), "credited identical; largest difference in chance per episode", f"{w:.1e}", f"{time.time() - t:.0f} s", flush=True)
if C in ("daphnet", "tdcsfog"):
    pd.DataFrame({"participant": ev.subj, "segment": ev.sid, "fog": ev.fog.astype(int), "element": element(m), "cue": np.asarray(load_cues(C, 42, H_)["burden", "primary"]).astype(int)}).to_csv(f"/tmp/w_{C}.csv" if False else sys.argv[0].replace("devcheck_chance_share.py", "") + f"results_devcheck/newref/example_{C}.csv", index=False)
