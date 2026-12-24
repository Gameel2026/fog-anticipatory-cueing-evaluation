import sys, os
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
seeds = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (42, 1, 2, 3, 4)
sys.argv = [sys.argv[0], "none"]
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE); sys.path.insert(0, HERE)
import pandas as pd
OUT = os.path.join("results_devcheck", "loco"); os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 220)

LAB3 = ("tdcsfog", "daphnet", "multimodal")
FIVE = ("tdcsfog", "defog", "daphnet", "multimodal", "fogstar")


def equal():
    import devcheck_chancecorr as cc
    sets = {"three screened": LAB3}
    for c in LAB3:
        sets[f"three without {c}"] = tuple(x for x in LAB3 if x != c)
    for c in LAB3:
        sets[f"{c} only"] = (c,)
    sets["five with reference"] = FIVE
    for c in FIVE:
        sets[f"five without {c}"] = tuple(x for x in FIVE if x != c)
    sets["tdcsfog+defog+daphnet"] = ("tdcsfog", "defog", "daphnet")
    sets["defog only"] = ("defog",)
    sets["fogstar only"] = ("fogstar",)
    rows = []
    for k, cl in sets.items():
        T, _ = cc.terms(cl, "mean"); ep = T["ep"] / 100
        ex = {s: T[s + "obs"] - T[s + "null"] for s in cc.NAMES.values()}
        for lab, d in (("H - chance", ex["H"]), ("D* - chance", ex["D*"]), ("HGB-D - chance", ex["HGB-D"]), ("A - chance", ex["A"]),
                       ("H - D* above chance", ex["H"] - ex["D*"]), ("HGB-D - D* (learner+features)", ex["HGB-D"] - ex["D*"]),
                       ("H - HGB-D (target)", ex["H"] - ex["HGB-D"]), ("H - D* apparent", T["Hobs"] - T["D*obs"])):
            e, lo, hi, p = cc.ci(d, ep)
            rows.append({"set": k, "cohorts": "+".join(cl), "quantity": lab, "est": e, "lo": lo, "hi": hi, "p": p,
                         "participants": len(ep), "episodes": T["ep"].sum()})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "loco_equal_cueon_seeds5.csv"), index=False)
    print(R.round(3).to_string(index=False))


def inflation():
    import devcheck_inflation5 as d5
    per, use, mixed, sup = d5.per_cohort(seeds)
    tag = "seed42" if seeds == (42,) else "seeds5"
    sets = [("all", list(use))] + [(f"without {c}", [x for x in use if x != c]) for c in use] + [(f"{c} only", [c]) for c in use]
    if "multimodal" in use:
        sets += [("multimodal+daphnet", ["multimodal", "daphnet"]), ("tdcsfog+multimodal+daphnet", ["tdcsfog", "multimodal", "daphnet"])]
    rows = []
    for k, cl in sets:
        R = d5.cascade(per, cl); R = R[(R.block == "cumulative") & R.controller.isin(["H", "D*", "H - D*"])]
        for _, r in R.iterrows():
            rows.append({"set": k, "cohorts": "+".join(cl), "stage": r["stage"], "controller": r["controller"],
                         "est": r["apparent anticipation (% of episodes)"], "lo": r["lo"], "hi": r["hi"],
                         "FoG time under cue (%)": r.get("FoG time under cue (%)"), "FD/h": r.get("FD/h"),
                         "episodes": sum(per[c]["ep"].sum() for c in cl)})
    X = pd.DataFrame(rows); X.to_csv(os.path.join(OUT, f"loco_inflation_{tag}.csv"), index=False)
    print("cohorts", use, "excluded", mixed)
    print(X.round(2).to_string(index=False))


def onset():
    import devcheck_onsetchance as oc
    rows = []
    for d in oc.SHIFTS:
        T = oc.terms(d, oc.SEEDS); ep = T["ep"] / 100
        for s in oc.NAMES.values():
            a = oc.ci(T[s + "obs"] - T[s + "null"], ep)
            rows.append({"shift_s": d * 0.5, "controller": s, "above": a[0], "lo": a[1], "hi": a[2], "p": a[3],
                         "timely%": 100 * T[s + "obs"].sum() / T["ep"].sum(), "chance%": 100 * T[s + "null"].sum() / T["ep"].sum()})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "onset_shift_vs_chance_seeds5.csv"), index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    if mode in ("equal", "all"):
        equal()
    if mode in ("inflation", "all"):
        inflation()
    if mode in ("onset", "all"):
        onset()
