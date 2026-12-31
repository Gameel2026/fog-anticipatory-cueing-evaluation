import sys
M = sys.argv[1:]; sys.argv = sys.argv[:1]
from devcheck_v19lib import *
import devcheck_bca as bc
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 900); pd.set_option("display.max_columns", 40)
O2 = os.path.join("results_devcheck", "v20"); PUB = ("three_windows_6s", "single_window_2s"); LV = ("0.05", "0.10", "0.20", "0.30", "0.40"); CT = ("H", "HGB-D", "A", "D*"); Z = {}
WT = {**{k: {k: 1} for k in CT}, "H - HGB-D": W["H - HGB-D"], "A - D*": W["A - D*"], "target": W["target"]}


def z(c, k):
    if c not in Z:
        q = [np.load(os.path.join(O2, "parts", f"{c}_seed{s}.npz")) for s in S]; Z[c] = {f: sum(x[f].astype(float) for x in q) / 5 for f in q[0].files}
    return Z[c][k]


def mixw(cl, w, v, p, u):
    return [sum(a * z(c, f"{n}|{v}|{p}|{u}") for n, a in w.items()) for c in cl]


def eqboot(x, d, co, m, nb=None):          # equal weight per cohort: mean of the cohort ratios, participants resampled inside each cohort
    k = d > 0; x, d, co = x[k], d[k], co[k]; n = len(d); u = np.unique(co); co = np.searchsorted(u, co); rng = np.random.default_rng(2026); ix = [np.flatnonzero(co == i) for i in range(len(u))]
    B = [np.concatenate([rng.choice(j, len(j)) for j in ix]) for _ in range(nb or NB)]; f = lambda b: m * np.mean(np.bincount(co[b], x[b], len(u)) / np.maximum(np.bincount(co[b], d[b], len(u)), 1e-9)); r = bc.bca(f, B, n); return r[0], r[3], r[4]


def boot(cl, w, v, p, col, den, m):
    x = np.concatenate([q[:, col] for q in mixw(cl, w, v, p, "burden")]); d = np.concatenate([z(c, den) for c in cl]); k = d > 0
    if EQ:
        return eqboot(x, d, np.repeat(np.arange(len(cl)), [len(z(c, den)) for c in cl]), m)
    x, d = x[k], d[k]; n = len(d); rng = np.random.default_rng(2026); B = [rng.integers(0, n, n) for _ in range(NB)]; r = bc.bca(lambda b: m * x[b].sum() / max(d[b].sum(), 1e-9), B, n); return r[0], r[3], r[4]


def rules(v, pts, name, sets):
    R = []
    for l in sets:
        P = pool(SETS[l])
        for p in pts:
            for u in PUB + ("timely",):
                for k in WT:
                    r = P.rates(mixw(SETS[l], WT[k], v, p, u)); R.append({"set": l, "point": p, "rule": u, "quantity": k, **{f"{a}{b}": r[c][i] for a, c in (("credited", "obs"), ("chance", "null"), ("diff", "diff"), ("share", "share")) for i, b in enumerate(("", " lo", " hi"))}})
    R = pd.DataFrame(R); R.to_csv(os.path.join(O2, name), index=False)
    for a in ("credited", "chance", "diff", "share"):
        R[a + "_"] = [f1(x) for x in R[[a, a + " lo", a + " hi"]].to_numpy()]
    return R


ALLS = ("five", "two further", "three", "home", "tdcsfog", "daphnet", "multimodal", "fogstar", "stanford", "abc")
if "levels" in M:
    R = rules("main", LV + ("own",), "cueon_levels.csv", ALLS); C = ["set", "point", "quantity", "credited_", "chance_", "diff_", "share_"]
    for u in PUB:
        print("\n", u); print(R[(R["rule"] == u) & R.quantity.isin(["H", "HGB-D", "H - HGB-D"]) & R["set"].isin(["five", "two further"])][C].to_string(index=False))
    print(R[R["rule"].isin(PUB) & R.quantity.isin(["H", "HGB-D"])].pivot_table(index=["rule", "quantity", "set"], columns="point", values="share").round(0).to_string())
if "raw" in M:
    R = rules("raw", ("own", "eq") + LV, "raw_decisions.csv", ALLS); C = ["set", "point", "quantity", "credited_", "chance_", "diff_", "share_"]
    for u in PUB:
        print("\n", u); print(R[(R["rule"] == u) & R["set"].isin(["five", "two further"]) & R.point.isin(["own", "eq"]) & R.quantity.isin(CT + ("H - HGB-D", "target"))][C].to_string(index=False)); T = R[(R["rule"] == u) & R.quantity.isin(CT)]
        for p in ("own", "eq"):
            for q in ("credited", "diff"):
                print(p, q, {l: g.loc[g[q].idxmax(), "quantity"] for l, g in T[(T.point == p) & T["set"].isin(["tdcsfog", "daphnet", "multimodal", "home", "fogstar", "stanford", "abc"])].groupby("set")})
if "select" in M:
    R = []
    for v in ("main", "smooth 2 s", "smooth 4 s", "smooth 2 s, no hysteresis", "smooth 4 s, no hysteresis", "merged selection", "raw"):
        for l in ("five", "three", "home", "two further"):
            for k in ("H - HGB-D", "A - D*", "target", "H", "HGB-D"):
                t = pool(SETS[l]).flip(mixw(SETS[l], WT[k], v, "eq", "timely")); a, b = boot(SETS[l], WT[k], v, "eq", 0, "hours", 1), boot(SETS[l], WT[k], v, "eq", 1, "fog", 100); R.append({"selection": v, "set": l, "quantity": k, "fd": a[0], "fd lo": a[1], "fd hi": a[2], "fog": b[0], "fog lo": b[1], "fog hi": b[2], "timely": t[0], "timely lo": t[1], "timely hi": t[2], "p": t[3]})
    R = pd.DataFrame(R); R.to_csv(os.path.join(O2, "threshold_selection.csv"), index=False)
    for a in ("fd", "fog", "timely"):
        R[a + "_"] = [f1(x) for x in R[[a, a + " lo", a + " hi"]].to_numpy()]
    print(R[["set", "quantity", "selection", "fd_", "fog_", "timely_"]].sort_values(["set", "quantity"], kind="stable").to_string(index=False))
