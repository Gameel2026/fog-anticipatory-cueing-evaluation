import sys
M = sys.argv[1]; sys.argv = sys.argv[:1]
import devcheck_v19lib as vl
from devcheck_v19lib import *
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 900)
C3 = ("H", "H - HGB-D", "HGB-D - D*", "H - D*", "target", "learner", "HGB-D", "D*", "A")
SUB = {}


def sub(c):
    if c not in SUB:
        z = np.load(os.path.join(RF, f"{c}_subset.npz")); SUB[c] = {k: z[k] for k in z.files}
    return SUB[c]


def flipc(cl, w, get, tag="const"):
    return pool(cl, tag).flip([sum(v * get(c, s) for s, v in w.items()) for c in cl], mc=mx5.N_INV)


def add(R, check, l, get, tag="const", ks=C3):
    for k in ks:
        r = flipc(SETS[l], W[k], get, tag); R.append({"check": check, "set": l, "quantity": k, "est": r[0], "lo": r[1], "hi": r[2], "p": r[3]})


def shifts():
    R = []
    for d in (-2, -1, 0, 1, 2):
        Z = {c: np.load(os.path.join(RF, f"{c}_shift{d}.npz")) for c in FIVE + TW}; Z = {c: {k: z[k] for k in z.files if "|" in k} for c, z in Z.items()}
        for l in ("five", "three", "home"):
            add(R, f"onset {d / 2:+.1f} s", l, lambda c, s: sum(Z[c][f"{sd}|{s}"] for sd in S) / 5, f"shift{d}")
    Z = {c: np.load(os.path.join(RF, f"{c}_gap.npz")) for c in FIVE}; Z = {c: {k: z[k] for k in z.files if "|" in k} for c, z in Z.items()}
    for g in ("1 s", "3 s"):
        for l in ("five", "three", "home"):
            add(R, f"merge gap {g}", l, lambda c, s: sum(Z[c][f"{sd}|{s}|{g}"] for sd in S) / 5)
    return R


def subsets():
    R = []
    for g in ("1-2 s", "2.5-4 s"):
        for l in ("five", "three"):
            add(R, f"lead {g}", l, lambda c, s: sum(sub(c)[f"{sd}|{s}|{g}|all"] for sd in S) / 5)
    for c0, gs in (("tdcsfog", ("OFF", "ON", "start hesitation")), ("defog", ("OFF", "ON"))):
        for g in gs:
            vl._c[c0, g] = {"A": sub(c0)["A"], "pc": sub(c0)["pc"], "H": sub(c0)[f"H|{g}"], "ep": sub(c0)[f"ep|{g}"]}; SETS[c0] = (c0,); add(R, f"{c0} {g} ({int(vl._c[c0, g]['ep'].sum())} episodes, {int((vl._c[c0, g]['ep'] > 0).sum())} participants)", c0, lambda c, s: sum(sub(c)[f"{sd}|{s}|timely|{g}"] for sd in S) / 5, g)
    F = []
    for l in ("five", "two further"):
        for k in ("H", "HGB-D", "H - HGB-D", "target"):
            q = pool(SETS[l]).rates([sum(v * sum(sub(c)[f"{sd}|{s}|first trigger|all"] for sd in S) / 5 for s, v in W[k].items()) for c in SETS[l]], ("obs", "null", "diff")); F.append({"set": l, "quantity": k, **{f"{a}{b}": q[a][i] for a in q for i, b in enumerate(("", " lo", " hi"))}})
    F = pd.DataFrame(F); F.to_csv(os.path.join(OUT, "first_trigger_only.csv"), index=False); print(F.round(1).to_string(index=False)); return R


def seeds():
    R = []
    for l in ("five", "three"):
        for k in C3:
            v = [pool(SETS[l]).flip(combo(SETS[l], W[k], "eq", "timely", (sd,)), mc=20000) for sd in S]; R.append({"check": "seeds", "set": l, "quantity": k, "est": np.nan, "lo": min(x[0] for x in v), "hi": max(x[0] for x in v), "p": np.nan})
            P = pool(SETS[l]); o, z = P.totals(combo(SETS[l], W[k], "eq", "timely")); j = 100 * ((o - z) / P.E)[P.nb + 1:][P.ep > 0]; R.append({"check": "leave one participant out", "set": l, "quantity": k, "est": np.nan, "lo": j.min(), "hi": j.max(), "p": np.nan})
            q = [pool((c,)).flip(combo((c,), W[k], "eq", "timely"), mc=2000)[0] for c in SETS[l]]; P1 = [pool((c,)) for c in SETS[l]]; x = np.mean([100 * (a - b) / p.E for p, (a, b) in zip(P1, [p.totals(combo((c,), W[k], "eq", "timely")) for p, c in zip(P1, SETS[l])])] if False else [[y] for y in q]); R.append({"check": "mean of cohort estimates", "set": l, "quantity": k, "est": x, "lo": np.nan, "hi": np.nan, "p": np.nan})
            w = [combo(tuple(x for x in SETS[l] if x != c), W[k], "eq", "timely") for c in SETS[l]]; e = [pool(tuple(x for x in SETS[l] if x != c)).flip(q, mc=2000)[0] for c, q in zip(SETS[l], w)]; R.append({"check": "leave one cohort out", "set": l, "quantity": k, "est": np.nan, "lo": min(e), "hi": max(e), "p": np.nan})
    return R


def frontier():
    KEYS = ("0.05", "T2-5", "T2-4", "T2-3", "T2-2", "T2-1", "primary", "T2+1", "T2+2", "T2+3", "T2+4", "T2+5", "0.10", "0.15", "0.20", "0.30", "0.40", "0.50", "d_target"); FD = {}
    for c in FIVE:
        for sd in S:
            T = pd.read_csv(terms_file(c, sd), usecols=["controller", "variant", "key", "fd", "hours", "fog_on", "fog_windows"]); T = T[T.variant == "burden"]
            for s, n in N.items():
                g = T[T.controller == n]
                for k in KEYS:
                    h = g[g.key == k]; FD[c, s, k] = FD.get((c, s, k), 0) + np.array([h.fd.sum(), h.hours.sum(), h.fog_on.sum(), h.fog_windows.sum()]) / 5
    R = []
    for l in ("five", "three"):
        cl = SETS[l]; X = {}
        for s in N:
            x = np.array([sum(FD[c, s, k][0] for c in cl) / sum(FD[c, s, k][1] for c in cl) for k in KEYS]); g = np.array([100 * sum(FD[c, s, k][2] for c in cl) / sum(FD[c, s, k][3] for c in cl) for k in KEYS]); o = np.argsort(x); X[s] = (x[o], [KEYS[i] for i in o], g[o])
        lo, hi = max(x[0][0] for x in X.values()), min(x[0][-1] for x in X.values()); print(l, "common range", round(lo, 1), round(hi, 1))
        for r in (12.5, 20, 25, 30, 40, 50, 60, 70, 80):
            if not lo <= r <= hi:
                continue
            def get(c, s):
                x, ks, _ = X[s]; j = np.searchsorted(x, r); j = max(j, 1); t = (r - x[j - 1]) / (x[j] - x[j - 1]); return (1 - t) * part(c, s, ks[j - 1], "timely") + t * part(c, s, ks[j], "timely")
            add(R, f"frontier {r} per hour", l, get, ks=("H", "HGB-D", "H - HGB-D", "target", "H - D*")); R += [{"check": f"frontier {r} per hour, FoG time", "set": l, "quantity": s, "est": np.interp(r, X[s][0], X[s][2])} for s in N]
    return R


def extra():
    E = {"G23-D": "G23 detection model", "G23-A": "G23 anticipation model", "start-sustain": "Start-sustain", "selected hybrid": "Selected hybrid", "off-delay": "H with off-delay"}; R = []
    Q = {"learner alone, detection (G23-D - D*)": {"G23-D": 1, "D*": -1}, "learner alone, pre-FoG (G23-A - A)": {"G23-A": 1, "A": -1}, "feature set, detection (HGB-D - G23-D)": {"HGB-D": 1, "G23-D": -1}, "feature set, pre-FoG (H - G23-A)": {"H": 1, "G23-A": -1}, "start-sustain - H": {"start-sustain": 1, "H": -1}, "start-sustain - HGB-D": {"start-sustain": 1, "HGB-D": -1}, "selected hybrid - H": {"selected hybrid": 1, "H": -1}, "start-sustain": {"start-sustain": 1}}
    for l in ("five", "three", "five and Twente"):
        for k, w in Q.items():
            P = pool(SETS[l]); q = [sum(v * part(c, E.get(s, s), "eq", "timely") for s, v in w.items()) for c in SETS[l]]; r = P.flip(q); R.append({"check": "extra", "set": l, "quantity": k, "est": r[0], "lo": r[1], "hi": r[2], "p": r[3]})
    F = {"RFF-D": "RFF detection model", "RFF-A": "RFF anticipation model"}
    for k, w in {"features on the random forest, detection (seed 42)": {"RFF-D": 1, "D*": -1}, "features on the random forest, pre-FoG (seed 42)": {"RFF-A": 1, "A": -1}, "learner on all features, detection (seed 42)": {"HGB-D": 1, "RFF-D": -1}, "learner on all features, pre-FoG (seed 42)": {"H": 1, "RFF-A": -1}}.items():
        P = pool(THREE); r = P.flip([sum(v * part(c, F.get(s, s), "eq", "timely", (42,)) for s, v in w.items()) for c in THREE]); R.append({"check": "extra", "set": "three", "quantity": k, "est": r[0], "lo": r[1], "hi": r[2], "p": r[3]})
    return R


def size():
    R = []
    for l in ("five", "three"):
        P = pool(SETS[l])
        for k in ("H - HGB-D", "target", "H - D*"):
            d = P.infl(combo(SETS[l], W[k], "eq", "timely")); e = P.ep; n = len(e); m = int((e > 0).sum()); th = d.sum() / e.sum(); se = np.sqrt(n / (n - 1) * ((d - th * e) ** 2).sum()) / e.sum(); R.append({"check": "sample size", "set": l, "quantity": k, "est": 100 * th, "se": 100 * se, **{f"{x} pp": int(np.ceil((norm.ppf(.975) + norm.ppf(.8)) ** 2 * se ** 2 * m / (x / 100) ** 2)) for x in (1.5, 2.0, 2.4, 3.0)}, "participants with episodes": m})
    rows = []
    for k in ("H", "D*", "HGB-D", "A"):
        for nm, cl in (("seven", FIVE + TWO), ("eight", ALL)):
            p = np.array([pool((c,)).flip(combo((c,), W[k], "eq", "timely"))[3] for c in cl]); o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])); rows += [{"family": nm, "controller": k, "cohort": c, "p": x, "Holm": y} for c, x, y in zip(cl, p, a)]
    H = pd.DataFrame(rows); H.to_csv(os.path.join(OUT, "holm.csv"), index=False); print(H.round(4).to_string(index=False)); return R


R = pd.DataFrame({"shifts": shifts, "subsets": subsets, "seeds": seeds, "frontier": frontier, "extra": extra, "size": size}[M]()); R.to_csv(os.path.join(OUT, f"rest_{M}.csv"), index=False)
if "lo" in R:
    R["v"] = [f"{a:.1f} [{b:.1f}, {c:.1f}]" for a, b, c in R[["est", "lo", "hi"]].to_numpy()]; print(R[["check", "set", "quantity", "v", "p"]].round(3).to_string(index=False))
else:
    print(R.round(2).to_string(index=False))
