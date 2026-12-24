import os, itertools, math
import numpy as np, pandas as pd
import devcheck_inflation as di
import devcheck_bca as bc
from devcheck_ctl import ARGS, D_, H_, A_, OUTC

SEEDS = (42, 1, 2, 3, 4)
CHOICES = ("restart rule", "timely rule", "operating point", "chance reference")
NAMES = list(di.CTL) + [di.CAP(n) for n in di.CTL]
PLACE = {"range": lambda lo, hi: (lo, hi), "low end": lambda lo, hi: (lo, lo), "midpoint": lambda lo, hi: ((lo + hi) / 2,) * 2, "high end": lambda lo, hi: (hi, hi)}


def per_cohort(seeds=SEEDS, place="range"):
    per, sup = {}, []
    for c in di.REF:
        Ts = {s: pd.read_csv(os.path.join(OUTC, c, f"seed{s}", "terms_inflation.csv")) for s in seeds}
        lohi = {}
        for s, T in Ts.items():
            xs = [di.curve(T, n)[0] for n in NAMES]; lo, hi = max(min(v) for v in xs), min(max(v) for v in xs)
            lohi[s] = (lo, hi); sup.append({"cohort": c, "seed": s, "support_lo_FD_per_h": lo, "support_hi_FD_per_h": hi, "width": hi - lo, "enters": hi > lo})
        T0 = Ts[seeds[0]]; g0 = T0[(T0.controller == D_) & (T0.variant == "burden") & (T0.key == "primary")]
        own = {n: {q: np.mean([di.own(T, n)[q] for T in Ts.values()], axis=0) for q in di.Q} for n in NAMES}
        ok = all(hi > lo for lo, hi in lohi.values())
        fd = {n: {q: np.mean([di.matched(T, n, *PLACE[place](*lohi[s]))[q] for s, T in Ts.items()], axis=0) for q in di.Q} for n in NAMES} if ok else None
        per[c] = {"ep": g0["episodes"].to_numpy(), "hrs": g0["hours"].to_numpy(), "own": own, "fd": fd, "mixed": len({hi > lo for lo, hi in lohi.values()}) > 1}
    return per, [c for c in di.REF if per[c]["fd"] is not None], [c for c in di.REF if per[c]["mixed"]], pd.DataFrame(sup)


def cascade(per, use):
    E = np.concatenate([per[c]["ep"] for c in use]); hrs = np.concatenate([per[c]["hrs"] for c in use])
    stages = [("Conventional: restart rule allowed, raw timely, own operating point, no chance reference", "own", True, "timely_raw", None),
              ("No restart rule", "own", False, "timely_raw", None), ("Merged timely rule", "own", False, "timely_lead1", None),
              ("Matched FD", "fd", False, "timely_lead1", None), ("Validated chance reference subtracted (ours)", "fd", False, "timely_lead1", "null_lead1")]
    alone = [("Ours", "fd", False, "timely_lead1", "null_lead1"), ("Ours + restart rule", "fd", True, "timely_lead1", "null_lead1"),
             ("Ours + raw timely", "fd", False, "timely_raw", "null_raw"), ("Ours + own operating point", "own", False, "timely_lead1", "null_lead1"),
             ("Ours, no chance reference", "fd", False, "timely_lead1", None)]
    rng = np.random.default_rng(2026); n = len(E); B = [rng.integers(0, n, n) for _ in range(2000)]
    out = []
    for block, spec in (("cumulative", stages), ("one at a time", alone)):
        for lab, where, cap, q, nq in spec:
            g = lambda k, qq: np.concatenate([per[c][where][k][qq] for c in use])
            for nm, s in di.CTL.items():
                k = di.CAP(nm) if cap else nm
                num = g(k, q) - (g(k, nq) if nq else 0)
                r = bc.bca(lambda b, num=num: 100 * num[b].sum() / E[b].sum(), B, n)
                out.append({"block": block, "stage": lab, "controller": s, "apparent anticipation (% of episodes)": r[0], "lo": r[3], "hi": r[4],
                            "pct_lo": r[1], "pct_hi": r[2], "FoG time under cue (%)": 100 * g(k, "fog_on").sum() / g(k, "fog_windows").sum(), "FD/h": g(k, "fd").sum() / hrs.sum()})
            for x, o in ((H_, D_), (A_, D_)):
                kx, ko = (di.CAP(x), di.CAP(o)) if cap else (x, o)
                d = (g(kx, q) - (g(kx, nq) if nq else 0)) - (g(ko, q) - (g(ko, nq) if nq else 0))
                r = bc.bca(lambda b, d=d: 100 * d[b].sum() / E[b].sum(), B, n)
                out.append({"block": block, "stage": lab, "controller": f"{di.CTL[x]} - {di.CTL[o]}", "apparent anticipation (% of episodes)": r[0], "lo": r[3], "hi": r[4], "pct_lo": r[1], "pct_hi": r[2]})
    R = pd.DataFrame(out); R["cohorts"] = " ".join(use); R["interval"] = "BCa participant bootstrap, 2000 resamples"
    return R


def value(per, use, S, which):
    cap = "restart rule" not in S
    q, nq = ("timely_lead1", "null_lead1") if "timely rule" in S else ("timely_raw", "null_raw")
    where = "fd" if "operating point" in S else "own"; sub = "chance reference" in S
    E = np.concatenate([per[c]["ep"] for c in use])
    def ctl(nm):
        k = di.CAP(nm) if cap else nm
        g = lambda qq: np.concatenate([per[c][where][k][qq] for c in use])
        return g(q) - (g(nq) if sub else 0)
    inv = {v: k for k, v in di.CTL.items()}
    num = ctl(inv["H"]) - ctl(inv["D*"]) if which == "H - D*" else ctl(inv[which])
    return 100 * num.sum() / E.sum()


def shapley(per, use):
    rows = []
    for which in ("H - D*", "H", "A", "HGB-D", "D*"):
        v = {S: value(per, use, set(S), which) for r in range(5) for S in itertools.combinations(CHOICES, r)}
        full, none = v[CHOICES], v[()]
        for i in CHOICES:
            phi = 0.0; others = [x for x in CHOICES if x != i]
            for r in range(4):
                for S in itertools.combinations(others, r):
                    Si = tuple(x for x in CHOICES if x in S or x == i)
                    phi += math.factorial(r) * math.factorial(3 - r) / math.factorial(4) * (v[S] - v[Si])
            rows.append({"quantity": which, "choice": i, "shapley_pp": phi, "share_%": 100 * phi / (none - full) if none != full else np.nan,
                         "conventional_pp": none, "ours_pp": full, "inflation_pp": none - full, "cohorts": " ".join(use)})
        for S, val in v.items():
            rows.append({"quantity": which, "choice": "subset: " + (", ".join(S) if S else "none"), "value_pp": val})
    return pd.DataFrame(rows)


def sensitivity():
    rows = []
    for lab, sds in (("seed 42", (42,)), ("five seeds", SEEDS)):
        for place in PLACE:
            per, use, mixed, _ = per_cohort(sds, place)
            sets = [("cohorts entering every seed", use)] + ([("without tdcsfog", [c for c in use if c != "tdcsfog"])] if place == "range" else [])
            for nm, cl in sets:
                R = cascade(per, cl)
                R = R[(R.block == "cumulative") & R.stage.isin(["Matched FD", "Validated chance reference subtracted (ours)"]) & R.controller.isin(["H", "H - D*"])]
                for _, r in R.iterrows():
                    rows.append({"seeds": lab, "match within common range": place, "cohort set": nm, "cohorts": " ".join(cl), "stage": r["stage"], "controller": r["controller"],
                                 "est": r["apparent anticipation (% of episodes)"], "lo": r["lo"], "hi": r["hi"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 50)
    if ARGS[0] == "run":
        for s in (int(x) for x in ARGS[2].split(",")):
            di.SEED = s
            for c in ARGS[1].split(","):
                di.capped(c, int(os.environ.get("JOBS", "3"))); di.terms(c)
    elif ARGS[0] == "sensitivity":
        X = sensitivity(); X.to_csv(os.path.join(OUTC, "inflation_sensitivity.csv"), index=False); print(X.round(2).to_string(index=False))
    else:
        per, use, mixed, sup = per_cohort()
        sup.to_csv(os.path.join(OUTC, "inflation_support_by_seed.csv"), index=False); print(sup.round(1).to_string(index=False))
        tag = "_commonset" if mixed else ""
        R = cascade(per, use); R.to_csv(os.path.join(OUTC, f"inflation_seeds5{tag}.csv"), index=False)
        S = shapley(per, use); S.to_csv(os.path.join(OUTC, f"inflation_shapley_seeds5{tag}.csv"), index=False)
        if mixed:
            p42 = per_cohort((42,))[0]
            cascade(p42, use).to_csv(os.path.join(OUTC, "inflation_seed42_commonset.csv"), index=False)
            shapley(p42, use).to_csv(os.path.join(OUTC, "inflation_shapley_seed42_commonset.csv"), index=False)
            print("cohort set differs between seeds:", mixed, "; five-seed estimate on", use)
        print(R.round(2).to_string(index=False)); print(S[S.choice.isin(CHOICES)].round(2).to_string(index=False))
