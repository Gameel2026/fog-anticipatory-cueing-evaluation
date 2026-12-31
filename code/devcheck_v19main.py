import sys
M = sys.argv[1]; sys.argv = sys.argv[:1]
from devcheck_v19lib import *
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 900); pd.set_option("display.max_columns", 40)
K = ("H", "D*", "HGB-D", "A", "H - D*", "HGB-D - D*", "H - A", "H - HGB-D", "A - D*", "target", "learner")


def equal():
    R = []
    for l in ("three", "five", "home", "two further", "seven", "five and Twente", "three and Twente", "eight") + tuple(c for c in ALL if c != "defog"):
        for pt in ("eq", "target10"):
            P = pool(SETS[l])
            for k in K:
                q = combo(SETS[l], W[k], pt, "timely"); a = P.flip(q); b = P.flip(q, fixed=True) if pt == "eq" else (np.nan,) * 4; r = P.rates(q); R.append({"set": l, "point": pt, "quantity": k, "est": a[0], "lo": a[1], "hi": a[2], "p": a[3], "fixed lo": b[1], "fixed hi": b[2], "bca lo": r["diff"][1], "bca hi": r["diff"][2], "credited": r["obs"][0], "credited lo": r["obs"][1], "credited hi": r["obs"][2], "chance": r["null"][0], "chance lo": r["null"][1], "chance hi": r["null"][2]})
    R = pd.DataFrame(R); R.to_csv(os.path.join(OUT, "equal_cueon.csv"), index=False)
    R["sign-flip"] = [f1(x) for x in R[["est", "lo", "hi"]].to_numpy()]; R["regression fixed"] = [f"[{a:.1f}, {b:.1f}]" for a, b in R[["fixed lo", "fixed hi"]].to_numpy()]; R["BCa refit"] = [f"[{a:.1f}, {b:.1f}]" for a, b in R[["bca lo", "bca hi"]].to_numpy()]
    print(R[["set", "point", "quantity", "sign-flip", "p", "regression fixed", "BCa refit", "credited", "chance"]].round({"p": 4, "credited": 1, "chance": 1}).to_string(index=False))


def published():
    R = []
    for l in ("five", "five without FoG-STAR", "three", "home", "two further", "seven", "five and Twente", "eight") + tuple(c for c in ALL if c != "defog"):
        P = pool(SETS[l])
        for pt in ("own", "eq"):
            for u in ("three_windows_6s", "single_window_2s", "single runs", "timely"):
                for k in K:
                    r = P.rates(combo(SETS[l], W[k], pt, u)); R.append({"set": l, "point": pt, "rule": u, "quantity": k, **{f"{a}{b}": r[c][i] for a, c in (("credited", "obs"), ("chance", "null"), ("diff", "diff"), ("share", "share")) for i, b in enumerate(("", " lo", " hi"))}})
    R = pd.DataFrame(R); R.to_csv(os.path.join(OUT, "published_rules.csv"), index=False)
    for a in ("credited", "chance", "diff", "share"):
        R[a + "_"] = [f1(x) for x in R[[a, a + " lo", a + " hi"]].to_numpy()]
    print(R[R["rule"].isin(["three_windows_6s", "single_window_2s"]) & R.quantity.isin(["H", "D*", "HGB-D", "A", "H - HGB-D", "A - D*", "target"])][["set", "point", "rule", "quantity", "credited_", "chance_", "diff_", "share_"]].to_string(index=False))
    for u in ("three_windows_6s", "single_window_2s"):
        for q in ("credited", "diff"):
            T = R[(R.rule == u) & (R.point == "own") & R.quantity.isin(["H", "D*", "HGB-D", "A"]) & R["set"].isin(list(ALL) + ["home"])]; print(u, q, {s: g.loc[g[q].idxmax(), "quantity"] for s, g in T.groupby("set")})


def cascade():
    ST = (("single cue runs", "own", "single runs", "obs"), ("merged deliveries", "own", "timely", "obs"), ("matched false deliveries", "fd", "timely", "obs"), ("chance subtracted", "fd", "timely", "diff")); R = []
    sets = {l: SETS[l] for l in ("five", "three", "home", "two further", "seven", "five and Twente", "eight", "five without FoG-STAR")}; sets.update({f"five without {c}": tuple(x for x in FIVE if x != c) for c in FIVE[:4]})
    for l, cl in sets.items():
        P = pool(cl)
        for k in K:
            if k == "learner" or k == "A - D*":
                continue
            v = []
            for st, pt, u, w in ST:
                q = combo(cl, W[k], pt, u); o, z = P.totals(q); x = 100 * (o - (z if w == "diff" else 0)) / np.maximum(P.E, 1); v.append(x); R.append({"set": l, "quantity": k, "stage": st, **dict(zip(("est", "lo", "hi"), P.bca(x)))})
            R.append({"set": l, "quantity": k, "stage": "decrease", **dict(zip(("est", "lo", "hi"), P.bca(v[0] - v[3])))})
    R = pd.DataFrame(R); R.to_csv(os.path.join(OUT, "cascade.csv"), index=False); R["v"] = [f1(x) for x in R[["est", "lo", "hi"]].to_numpy()]; print(R.set_index(["quantity", "set", "stage"]).v.unstack()[[s[0] for s in ST] + ["decrease"]].to_string())
    import itertools, math
    C = ("merge", "matched", "chance"); H = []
    for l in ("five", "three", "home", "two further", "seven", "five and Twente"):
        P = pool(SETS[l])
        for k in ("H", "target", "H - D*"):
            V = {}
            for r in range(4):
                for s in itertools.combinations(C, r):
                    x = P.rates(combo(SETS[l], W[k], "fd" if "matched" in s else "own", "timely" if "merge" in s else "single runs"), ("diff" if "chance" in s else "obs",)); V[s] = next(iter(x.values()))[0]
            for i in C:
                o = [x for x in C if x != i]; phi = sum(math.factorial(r) * math.factorial(2 - r) / 6 * (V[s] - V[tuple(x for x in C if x in s or x == i)]) for r in range(3) for s in itertools.combinations(o, r)); H.append({"set": l, "quantity": k, "choice": i, "points": phi, "share": 100 * phi / (V[()] - V[C])})
    H = pd.DataFrame(H); H.to_csv(os.path.join(OUT, "shapley.csv"), index=False); print(H.round(1).to_string(index=False))


from devcheck_v19lib import EQ
def matching_only():
    import devcheck_refit as rf
    from devcheck_newref import Pseudo, credit, element, activity
    from devcheck_ctl import cohort_meta, full_ev, load_cues, Parallel, delayed
    def one(c):
        m = cohort_meta(c); ev = full_ev(m); p = Pseudo(ev, element(m)); si = np.unique(ev.subj, return_inverse=True)[1]; e = si[ev.es]; ns = si.max() + 1; o = {}
        for n, s in rf.SHORT.items():
            D = np.zeros(ns)
            for sd in S:
                q = load_cues(c, sd, n)
                for k, w in rf.nv.mixed(q, rf.cstar(c, sd)):
                    x = np.asarray(q[k], bool); a = credit(ev, p.at, x, "timely").astype(float); b = np.where(p.ok, p.chance(credit(ev, p.ctrl, x, "timely").astype(float)), a); D += w * np.bincount(e, weights=a - b, minlength=ns) / 5
            o[s] = D
        return c, o, np.bincount(e, minlength=ns).astype(float)
    Z = {c: (o, ep) for c, o, ep in Parallel(n_jobs=3)(delayed(one)(c) for c in ALL if c != "twente")}; R = []
    for l in ("three", "five", "home", "two further"):
        for k in ("H", "D*", "HGB-D", "A", "H - D*", "H - HGB-D", "target", "learner"):
            d = np.concatenate([sum(v * Z[c][0][s] for s, v in W[k].items()) for c in SETS[l]]); e = np.concatenate([Z[c][1] for c in SETS[l]]); cw = np.concatenate([np.full(len(Z[c][1]), 1 / Z[c][1].sum()) for c in SETS[l]]) if EQ else 1.0; r = mb.invert(d * cw, e * cw / 100, mc=mx5.N_INV); R.append({"set": l, "quantity": k, "est": r[0], "lo": r[3], "hi": r[4], "p": r[2]})
    R = pd.DataFrame(R); R.to_csv(os.path.join(OUT, "matching_only.csv"), index=False); print(R.round(3).to_string(index=False))


{"equal": equal, "published": published, "cascade": cascade, "matching": matching_only}[M]()
