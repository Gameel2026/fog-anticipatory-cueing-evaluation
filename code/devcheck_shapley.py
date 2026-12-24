import os, itertools, math
import numpy as np, pandas as pd
import devcheck_inflation as di
from devcheck_ctl import D_, OUTC

CHOICES = ("restart rule", "timely rule", "operating point", "chance reference")


def setup():
    per = {}
    for c in di.REF:
        T = pd.read_csv(os.path.join(OUTC, c, f"seed{di.SEED}", "terms_inflation.csv"))
        names = list(di.CTL) + [di.CAP(n) for n in di.CTL]; xs = {n: di.curve(T, n)[0] for n in names}
        lo, hi = max(min(v) for v in xs.values()), min(max(v) for v in xs.values())
        g0 = T[(T.controller == D_) & (T.variant == "burden") & (T.key == "primary")]
        per[c] = {"ep": g0["episodes"].to_numpy(), "own": {n: di.own(T, n) for n in names}, "fd": {n: di.matched(T, n, lo, hi) for n in names} if hi > lo else None}
    use = [c for c in di.REF if per[c]["fd"] is not None]
    return per, use


def value(per, use, S, which):
    cap = "restart rule" not in S
    q, nq = ("timely_lead1", "null_lead1") if "timely rule" in S else ("timely_raw", "null_raw")
    where = "fd" if "operating point" in S else "own"
    sub = "chance reference" in S
    E = np.concatenate([per[c]["ep"] for c in use])
    def ctl(nm):
        k = di.CAP(nm) if cap else nm
        g = lambda qq: np.concatenate([per[c][where][k][qq] for c in use])
        return g(q) - (g(nq) if sub else 0)
    inv = {v: k for k, v in di.CTL.items()}
    num = ctl(inv["H"]) - ctl(inv["D*"]) if which == "H - D*" else ctl(inv[which])
    return 100 * num.sum() / E.sum()


def main():
    per, use = setup()
    rows = []
    for which in ("H - D*", "H", "A", "HGB-D", "D*"):
        v = {S: value(per, use, set(S), which) for r in range(5) for S in itertools.combinations(CHOICES, r)}
        full, none = v[CHOICES], v[()]
        for i in CHOICES:
            phi = 0.0
            others = [x for x in CHOICES if x != i]
            for r in range(4):
                for S in itertools.combinations(others, r):
                    Si = tuple(x for x in CHOICES if x in S or x == i)
                    wgt = math.factorial(r) * math.factorial(3 - r) / math.factorial(4)
                    phi += wgt * (v[S] - v[Si])
            rows.append({"quantity": which, "choice": i, "shapley_pp": phi, "share_%": 100 * phi / (none - full) if none != full else np.nan,
                         "conventional_pp": none, "ours_pp": full, "inflation_pp": none - full, "cohorts": " ".join(use)})
        for S, val in v.items():
            rows.append({"quantity": which, "choice": "subset: " + (", ".join(S) if S else "none"), "value_pp": val})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "inflation_shapley_seed42.csv"), index=False)
    pd.set_option("display.width", 220)
    print(R[R.choice.isin(CHOICES)].round(2).to_string(index=False))
    chk = pd.read_csv(os.path.join(OUTC, "inflation_seed42.csv")) if os.path.exists(os.path.join(OUTC, "inflation_seed42.csv")) else None
    if chk is not None:
        print(chk.head(12).to_string())


if __name__ == "__main__":
    main()
