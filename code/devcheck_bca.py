import os
import numpy as np, pandas as pd
from scipy.stats import norm
import devcheck_inflation as di
from devcheck_ctl import mx5, mb, A_, H_, HD, D_, OUTC, COHORTS, cohort_meta, full_ev, load_cues

SEEDS = (42, 1, 2, 3, 4)


def bca(stat, B, n):
    est = stat(np.arange(n)); tb = np.array([stat(b) for b in B])
    z0 = norm.ppf(np.clip((tb < est).mean() + 0.5 * (tb == est).mean(), 1e-6, 1 - 1e-6))
    jk = np.array([stat(np.delete(np.arange(n), i)) for i in range(n)]); dm = jk.mean() - jk
    a = (dm ** 3).sum() / (6 * ((dm ** 2).sum()) ** 1.5) if (dm ** 2).sum() > 0 else 0.0
    q = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in norm.ppf([0.025, 0.975])]
    return est, np.quantile(tb, 0.025), np.quantile(tb, 0.975), np.quantile(tb, q[0]), np.quantile(tb, q[1]), z0, a


def inflation():
    per = {}
    for c in di.REF:
        T = pd.read_csv(os.path.join(OUTC, c, f"seed{di.SEED}", "terms_inflation.csv"))
        names = list(di.CTL) + [di.CAP(n) for n in di.CTL]; xs = {n: di.curve(T, n)[0] for n in names}
        lo, hi = max(min(v) for v in xs.values()), min(max(v) for v in xs.values())
        g0 = T[(T.controller == D_) & (T.variant == "burden") & (T.key == "primary")]
        per[c] = {"ep": g0["episodes"].to_numpy(), "own": {n: di.own(T, n) for n in names}, "fd": {n: di.matched(T, n, lo, hi) for n in names} if hi > lo else None}
    use = [c for c in di.REF if per[c]["fd"] is not None]
    E = np.concatenate([per[c]["ep"] for c in use]); n = len(E)
    rng = np.random.default_rng(11); B = [rng.integers(0, n, n) for _ in range(1000)]
    stages = [("Conventional", "own", True, "timely_raw", None), ("No restart rule", "own", False, "timely_raw", None),
              ("Merged timely rule", "own", False, "timely_lead1", None), ("Matched FD", "fd", False, "timely_lead1", None),
              ("Chance reference subtracted", "fd", False, "timely_lead1", "null_lead1")]
    alone = [("Ours + restart rule", "fd", True, "timely_lead1", "null_lead1"), ("Ours + raw timely", "fd", False, "timely_raw", "null_raw"),
             ("Ours + own operating point", "own", False, "timely_lead1", "null_lead1"), ("Ours, no chance reference", "fd", False, "timely_lead1", None)]
    out = []
    for block, spec in (("cumulative", stages), ("one at a time", alone)):
        for lab, where, cap, q, nq in spec:
            g = lambda k, qq: np.concatenate([per[c][where][k][qq] for c in use])
            terms = {}
            for nm, s in di.CTL.items():
                k = di.CAP(nm) if cap else nm
                terms[s] = g(k, q) - (g(k, nq) if nq else 0)
            terms["H - D*"] = terms["H"] - terms["D*"]; terms["A - D*"] = terms["A"] - terms["D*"]
            for s, num in terms.items():
                r = bca(lambda b, num=num: 100 * num[b].sum() / E[b].sum(), B, n)
                out.append({"analysis": "inflation (Fig. 2)", "block": block, "stage": lab, "quantity": s, "est": r[0], "pct_lo": r[1], "pct_hi": r[2], "bca_lo": r[3], "bca_hi": r[4], "z0": r[5], "a": r[6], "null": 0.0})
    return out


def eq_counts(c, seed, ev, si, ns):
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    out = {}
    for nm in (A_, H_, HD, D_):
        cu = {k[1]: v for k, v in load_cues(c, seed, nm).items() if k[0] == "burden"}
        xs = [float(v.mean()) for v in cu.values()]
        f = lambda v: np.stack([mb.false_deliveries(ev, v), np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns), mb.light_counts(ev, v)["timely_lead1"]])
        out[nm] = mx5.interp_counts(xs, [f(v) for v in cu.values()], cs)
    return out


def learner():
    pairs = ((H_, A_, "H/A"), (HD, D_, "HGB-D/D*")); rows, pool = [], {p[2]: [] for p in pairs}
    for c in COHORTS:
        meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
        S = [eq_counts(c, sd, ev, si, ns) for sd in SEEDS]; M = {k: np.mean([s[k] for s in S], axis=0) for k in S[0]}
        for x, o, lab in pairs:
            pool[lab].append((M[x][0], M[o][0])); rows.append((c, lab, M[x][0], M[o][0]))
    for lab, L in pool.items():
        rows.append(("pooled, 6 cohorts", lab, np.concatenate([l[0] for l in L]), np.concatenate([l[1] for l in L])))
    rng = np.random.default_rng(2026); out = []
    for c, lab, x, o in rows:
        n = len(x); B = [rng.integers(0, n, n) for _ in range(2000)]
        r = bca(lambda b, x=x, o=o: x[b].sum() / max(o[b].sum(), 1e-9), B, n)
        out.append({"analysis": "false-delivery ratio", "block": c, "stage": "equal cue-on, five seeds", "quantity": lab, "est": r[0], "pct_lo": r[1], "pct_hi": r[2], "bca_lo": r[3], "bca_hi": r[4], "z0": r[5], "a": r[6], "null": 1.0})
    return out


if __name__ == "__main__":
    R = pd.DataFrame(learner() + inflation())
    side = lambda lo, hi, v: np.where(lo > v, "above", np.where(hi < v, "below", "includes"))
    R["pct_side"] = side(R.pct_lo, R.pct_hi, R["null"]); R["bca_side"] = side(R.bca_lo, R.bca_hi, R["null"]); R["conclusion_changes"] = R.pct_side != R.bca_side
    R.to_csv(os.path.join(OUTC, "bca_intervals.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(R.drop(columns=["analysis"]).round(3).to_string(index=False))
    print("conclusion changes:", int(R.conclusion_changes.sum()))
