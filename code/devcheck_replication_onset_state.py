import os, sys, json, glob
c, sd = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = [sys.argv[0], "none"]
import numpy as np, pandas as pd
import devcheck_replication as dr
import mx3_twente as m3, mx4_reeval as m4
from devcheck_ctl import cohort_meta, full_ev, load_cues, OUTC, D_, HD, H_, A_
from devcheck_episodes import weights
TMP = os.path.join(dr.OUTR, "onset_state_parts"); os.makedirs(TMP, exist_ok=True)
COLS = ["episodes", "on at onset", "timely", "started earlier than window", "restarted within 2 s"]

if c == "table":
    R = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(TMP, "*.csv"))]); G = R.groupby(["cohort", "controller", "kind"])[COLS + ["fog on", "fog", "nonfog on", "nonfog"]].sum().reset_index()
    for x in COLS[1:]:
        G[x + " %"] = 100 * G[x] / G["episodes"]
    G["FoG time under cue %"] = 100 * G["fog on"] / G["fog"]; G["non-FoG time under cue %"] = 100 * G["nonfog on"] / G["nonfog"]
    G = G[["cohort", "controller", "kind"] + [x + " %" for x in COLS[1:]] + ["FoG time under cue %", "non-FoG time under cue %"]]
    G.to_csv(os.path.join(dr.OUTR, "check_onset_state.csv"), index=False); pd.set_option("display.width", 250); print(G.round(1).to_string(index=False)); sys.exit()

meta = cohort_meta(c); ev = full_ev(meta); rows = []
ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)


def cat(bk):
    pre, streak, new = m3.onset_state(ev, bk)
    t = pre & (streak >= 2) & (streak <= m3.PRE_W) & new; on = ev.has_pre & bk[:, 0]
    return np.array([ev.has_pre.sum(), on.sum(), t.sum(), (on & (streak > m3.PRE_W)).sum(), (on & (streak >= 2) & (streak <= m3.PRE_W) & ~new).sum()], float)


cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0]); fog = ev.fog.astype(bool)
for nm, lab in ((D_, "D*"), (HD, "HGB-D"), (H_, "H"), (A_, "A")):
    q = load_cues(c, sd, nm); ks = [x for x in q if x[0] == "burden"]; i, j, w = weights([q[x].mean() for x in ks], cs); rng = np.random.default_rng([7, sd])
    o, n, f = np.zeros(5), np.zeros(5), np.zeros(2)
    for v, wt in ((q[ks[i]], 1 - w), (q[ks[j]], w)):
        v = np.asarray(v, bool); o += wt * cat(np.where(ev.back >= 0, v[np.maximum(ev.back, 0)], False)); f += wt * np.array([(v & fog).sum(), (v & ~fog).sum()])
        for _ in range(200):
            x = R.surrogate_values(ref, v, rng); n += wt * cat(x[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok) / 200
    for kind, a in (("observed", o), ("chance", n)):
        r = dict(zip(COLS, a)); r.update({"cohort": c, "controller": lab, "seed": sd, "kind": kind, "fog": fog.sum(), "nonfog": (~fog).sum(), "fog on": f[0] if kind == "observed" else np.nan, "nonfog on": f[1] if kind == "observed" else np.nan}); rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(TMP, f"{c}_{sd}.csv"), index=False)
