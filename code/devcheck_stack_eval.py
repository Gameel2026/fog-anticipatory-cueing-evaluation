import os
from devcheck_ctl import ARGS, np, pd, HD, H_, D_, A_, OUTC, load_cues, seed_avg
import devcheck_guard as G
from devcheck_hybrid2 import SEL
from devcheck_stack import ST, TAG


def load(c, s):
    d = os.path.join(OUTC, c, f"seed{s}"); T = pd.concat([pd.read_csv(os.path.join(d, f"terms_{k}.csv")) for k in ("base", "hybrid2", TAG)], ignore_index=True)
    T["c_star"] = float(T["c_star"].iloc[0]); T = T[T.controller.isin((ST, SEL, H_, HD, D_, A_))].reset_index(drop=True); return G.add_fog(T, c, s, load_cues)


def agg(c, seeds):
    Z = [load(c, s) for s in seeds]; a = seed_avg(Z); a["fog_on"] = np.mean([z["fog_on"].to_numpy() for z in Z], axis=0); return a


if __name__ == "__main__":
    seeds = tuple(int(x) for x in ARGS[0].split(",")); cs = tuple(ARGS[1].split(",")); tag = ARGS[2]
    T = {c: agg(c, seeds) for c in cs}; rows = []; lev = []
    for c, t in T.items():
        e, h = G.ep_hours(t); fw = G.fogw(t)
        for n in (ST, SEL, H_, HD, D_):
            a = G.levels(t, n, "matched FD", (ST, SEL, H_, HD, D_))
            if a is not None:
                lev.append({"cohort": c, "controller": n, "timely": 100 * a["timely_lead1"].sum() / e.sum(), "fog_time": 100 * a["fog_on"].sum() / fw.sum(), "fd": a["fd"].sum() / h.sum(), "cue_on": 100 * a["on_windows"].sum() / (7200 * h.sum())})
    for sc, q in [("pooled", cs)] + [(c, (c,)) for c in cs]:
        for how in ("matched FD", "equal cue-on"):
            for x, o in ((ST, H_), (ST, HD), (ST, SEL), (ST, D_), (ST, A_), (SEL, H_), (SEL, HD), (H_, HD), (H_, D_)):
                r = G.contrast([T[c] for c in q], x, o, how)
                if r is not None:
                    rows.append({"scope": sc, "how": how, "x": x, "o": o, **r})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, f"{TAG}_contrasts_{tag}.csv"), index=False); print(pd.DataFrame(lev).round(1).to_string(index=False))
    print(pd.DataFrame({"scope": R.scope, "how": R.how, "contrast": [f"{a[:16]} - {b[:16]}" for a, b in zip(R.x, R.o)], **{k: [G.fmt(r, k) for _, r in R.iterrows()] for k in ("timely", "fogtime", "cue_on", "fd")}}).to_string(index=False))
    g = lambda o: R[(R.scope == "pooled") & (R.how == "matched FD") & (R.x == ST) & (R.o == o)].iloc[0]
    h, d, y = g(H_), g(HD), g(SEL)
    v = {"1 timely vs H, lower > -1.5": h.timely_lo > -1.5, "2 FoG time vs HGB-D, lower > -3.0": d.fogtime_lo > -3.0, "3 better than selected hybrid": (y.timely_lo > 0 or y.fogtime_lo > 0) and not (y.timely_hi < 0 or y.fogtime_hi < 0), "4 cue-on vs H <= 0": h.cue_on <= 0}
    if tag != "dev":
        v.update({"29.2-2 FoG time vs H, lower > 0": h.fogtime_lo > 0, "29.2-4 timely vs HGB-D, lower > 0": d.timely_lo > 0})
    for k, b in v.items():
        print(k, "->", bool(b))
    print("VERDICT", tag, ":", "GO" if all(v.values()) else "NO-GO")
    cf = pd.concat([pd.read_csv(os.path.join(OUTC, c, f"seed{s}", f"{TAG}_coefficients.csv")).assign(cohort=c) for c in cs for s in seeds]); print(cf.groupby("cohort").median(numeric_only=True).drop(columns="subject").round(3).to_string())
