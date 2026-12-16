import os
from devcheck_ctl import np, pd, mx5, HD, H_, D_, A_, OUTC, seed_avg, support, ep_hours, load_cues
import devcheck_guard as G
from devcheck_hybrid2 import SEL

C, THREE = "defog", (D_, HD, H_)
STEPS = (("learner (HGB-D - D*)", HD, D_), ("target (H - HGB-D)", H_, HD), ("total (H - D*)", H_, D_), ("H - A", H_, A_), ("A - D*", A_, D_), ("hybrid - H", SEL, H_), ("hybrid - HGB-D", SEL, HD), ("hybrid - D*", SEL, D_))


def load(s, hyb):
    d = os.path.join(OUTC, C, f"seed{s}"); ks = ("base", "hybrid2") if hyb else ("base",); T = pd.concat([pd.read_csv(os.path.join(d, f"terms_{k}.csv")) for k in ks], ignore_index=True)
    T["c_star"] = float(T["c_star"].iloc[0]); T = T[T.controller.isin((D_, HD, H_, A_, SEL))].reset_index(drop=True); return G.add_fog(T, C, s, load_cues)


def agg(seeds, hyb):
    Z = [load(s, hyb) for s in seeds]; a = seed_avg(Z); a["fog_on"] = np.mean([z["fog_on"].to_numpy() for z in Z], axis=0); return a


if __name__ == "__main__":
    hyb = all(os.path.exists(os.path.join(OUTC, C, f"seed{s}", "terms_hybrid2.csv")) for s in mx5.SEEDS); rows, lev = [], []
    for tag, seeds in (("5 seeds", tuple(mx5.SEEDS)), ("seed 42", (42,))):
        t = agg(seeds, hyb); e, h = ep_hours(t); fw = G.fogw(t); xs, lo, hi = support(t, THREE); sup = {n: (round(min(v), 1), round(max(v), 1)) for n, v in support(t, (*THREE, A_) + ((SEL,) if hyb else ()))[0].items()}
        print(tag, "episodes", int(e.sum()), "patients with FoG", int((e > 0).sum()), "hours", round(h.sum(), 1), "FD/h range per controller", sup, "three-controller support", (round(lo, 1), round(hi, 1)))
        for how in ("matched FD", "equal cue-on"):
            for n in (D_, HD, H_, A_) + ((SEL,) if hyb else ()):
                a = G.levels(t, n, how, THREE if n in THREE else (*THREE, n))
                if a is not None:
                    lev.append({"seeds": tag, "how": how, "controller": n, "timely": 100 * a["timely_lead1"].sum() / e.sum(), "coverage": 100 * a["detected"].sum() / e.sum(), "fog_time": 100 * a["fog_on"].sum() / fw.sum(), "fd": a["fd"].sum() / h.sum(), "cue_on": 100 * a["on_windows"].sum() / (7200 * h.sum())})
            for st, x, o in STEPS:
                if SEL in (x, o) and not hyb:
                    continue
                for sup_name, nm in (("three-controller", THREE if A_ not in (x, o) and SEL not in (x, o) else None), ("pair", None)):
                    if how == "equal cue-on" and sup_name == "three-controller":
                        continue
                    r = G.contrast([t], x, o, how, nm)
                    rows.append({"seeds": tag, "how": how if how == "equal cue-on" else f"matched FD, {sup_name} support", "step": st, **({"note": "no common FD support"} if r is None else r)})
    R, L = pd.DataFrame(rows), pd.DataFrame(lev); R.to_csv(os.path.join(OUTC, "defog_contrasts_corrected.csv"), index=False); L.to_csv(os.path.join(OUTC, "defog_levels_corrected.csv"), index=False)
    print(L.round(1).to_string(index=False)); ok = R[R.timely.notna()] if "timely" in R else R
    print(pd.DataFrame({"seeds": ok.seeds, "how": ok.how, "step": ok.step, **{k: [G.fmt(r, k) for _, r in ok.iterrows()] for k in ("timely", "fogtime", "cue_on", "fd")}, "flag": ok.flag}).to_string(index=False))
    if "note" in R:
        print(R[R.note.notna()][["seeds", "how", "step", "note"]].to_string(index=False))
