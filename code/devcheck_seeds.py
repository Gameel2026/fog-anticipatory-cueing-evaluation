import os
from devcheck_ctl import ARGS, np, pd, mx5, HD, H_, D_, A_, OUTC, support, ep_hours, seed_avg
import devcheck_guard as G

POOL, CS = G.POOL, ("twente", "tdcsfog", "daphnet", "multimodal", "fogstar")
THREE = (D_, HD, H_)
STEPS = (("learner", HD, D_), ("target", H_, HD), ("total", H_, D_), ("H - A", H_, A_))


def agg(c, seeds):
    if not all(os.path.exists(os.path.join(OUTC, c, f"seed{s}", "terms_base.csv")) for s in seeds):
        return None
    Z = [G.load(c, s) for s in seeds]; a = seed_avg(Z); a["fog_on"] = np.mean([z["fog_on"].to_numpy() for z in Z], axis=0)
    return a


if __name__ == "__main__":
    rows, lev = [], []
    sets = {"42": {c: (42,) for c in CS}, "all": {c: tuple(mx5.SEEDS) for c in CS}}
    if ARGS and ARGS[0] == "partial":
        sets["all"]["tdcsfog"] = (42, 3, 4)
    for tag, S in sets.items():
        T = {c: agg(c, s) for c, s in S.items()}; T = {c: t for c, t in T.items() if t is not None}
        scopes = [("pooled", POOL), ("twente + tdcsfog", ("twente", "tdcsfog"))] + [(c, (c,)) for c in T]
        for c, t in T.items():
            e, h = ep_hours(t); fw = G.fogw(t); xs, lo, hi = support(t, THREE)
            for how in ("equal cue-on", "matched FD"):
                for n in (D_, HD, H_, A_):
                    a = G.levels(t, n, how, THREE if n != A_ else (D_, HD, H_, A_))
                    if a is not None:
                        lev.append({"seeds": tag, "cohort": c, "how": how, "controller": n, "support": f"{lo:.1f}-{hi:.1f}", "timely": 100 * a["timely_lead1"].sum() / e.sum(), "fog_time": 100 * a["fog_on"].sum() / fw.sum(), "fd": a["fd"].sum() / h.sum(), "cue_on": 100 * a["on_windows"].sum() / (7200 * h.sum())})
        for sc, cs in scopes:
            if not all(c in T for c in cs):
                continue
            for how in ("matched FD", "equal cue-on"):
                for st, x, o in STEPS:
                    r = G.contrast([T[c] for c in cs], x, o, how, THREE if A_ not in (x, o) else None)
                    if r is not None:
                        rows.append({"seeds": tag, "scope": sc, "how": how, "step": st, **r})
    R, L = pd.DataFrame(rows), pd.DataFrame(lev); R.to_csv(os.path.join(OUTC, "seed_aggregated_decomposition_merged.csv"), index=False); L.to_csv(os.path.join(OUTC, "seed_aggregated_levels_merged.csv"), index=False)
    print(L.round(1).to_string(index=False)); print(pd.DataFrame({k: R[k] for k in ("seeds", "scope", "how", "step")}).assign(**{k: [G.fmt(r, k) for _, r in R.iterrows()] for k in ("timely", "fogtime", "cue_on", "fd")}, flag=R.flag).to_string(index=False))
