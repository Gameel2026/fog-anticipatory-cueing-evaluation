import sys
M = sys.argv[1:]; sys.argv = sys.argv[:1]
from devcheck_v19lib import *
import devcheck_v19lib as lib
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 900); pd.set_option("display.max_columns", 60)
O1 = os.path.join("results_devcheck", "v21"); GP = os.path.join(O1, "parts"); RU = ("three_windows_6s", "single_window_2s", "timely"); PT = ("own", "eq", "0.05", "0.10", "0.20", "0.30", "0.40"); NM = {"H": "GB-preFoG", "HGB-D": "GB-detect", "A": "RF-preFoG", "D*": "RF-detect"}; Z = {}
SETX = ("five", "three", "home", "two further", "seven", "five without FoG-STAR", "tdcsfog", "daphnet", "multimodal", "fogstar", "stanford", "abc")


def z(c, k, pre=8):
    if (c, pre) not in Z:
        q = [np.load(os.path.join(GP, f"{c}_seed{s}_x{pre}.npz")) for s in S]; Z[c, pre] = {f: sum(x[f].astype(float) for x in q) / 5 for f in q[0].files}
    return Z[c, pre][k]


def divide(P, zs, gs):
    o, m = P.totals(zs); g = P.B @ np.concatenate(gs); E = np.maximum(P.E, 1); n = np.where(np.abs(o) < 1e-9, np.nan, o); r = {"credited": 100 * o / E, "general": 100 * g / E, "situation": 100 * (m - g) / E, "approach": 100 * (o - m) / E, "matched": 100 * m / E, "general share": 100 * g / n, "situation share": 100 * (m - g) / n, "approach share": 100 * (o - m) / n, "matched share": 100 * m / n}; return {k: P.bca(v) for k, v in r.items()}


def rows(sets, pts, pre=8, key="g", ctl=("H", "HGB-D", "A", "D*", "H - HGB-D"), rules=RU):
    R = []
    for l in sets:
        P = pool(SETS[l], "const" if pre == 8 else f"x{pre}")
        for n in ctl:
            for p in pts:
                for u in rules:
                    mk = lambda k: [sum(w * z(c, f"{a}|{p}|{u}|{k}", pre) for a, w in W[n].items()) for c in SETS[l]]; d = divide(P, mk("z"), mk(key)); R.append({"set": l, "controller": NM.get(n, "GB-preFoG - GB-detect"), "operating point": p, "rule": u, **{f"{k}{s}": v[i] for k, v in d.items() for i, s in enumerate(("", " lo", " hi"))}})
    return pd.DataFrame(R)


def show(R, cols, by=("set", "controller", "operating point")):
    T = R[list(by) + ["rule"]].copy()
    for k in cols:
        T[k] = [f1(x) for x in R[[k, k + " lo", k + " hi"]].to_numpy()]
    for u, q in T.groupby("rule", sort=False):
        print("\n" + u); print(q.drop(columns="rule").to_string(index=False))


if "split" in M:
    R = rows(SETX, PT); R.to_csv(os.path.join(O1, "three_parts.csv"), index=False); A = ["credited", "general", "situation", "approach"]; B = ["general share", "situation share", "approach share"]
    show(R[(R["operating point"] == "own") & R["set"].isin(SETX[:6])], A + B); q = R[R.controller.isin(["GB-preFoG", "GB-detect"]) & R["set"].isin(["five", "three", "two further"]) & ~R["operating point"].isin(["own", "eq"])]; show(q, B)
if "full" in M:
    R = rows(("five", "three"), ("own",), key="f"); R.to_csv(os.path.join(O1, "three_parts_full_zone.csv"), index=False); show(R, ["general share", "situation share", "approach share"])
if "gap" in M:
    a = rows(("five", "three", "home", "two further"), PT, 20); a.to_csv(os.path.join(O1, "exclusion_10s.csv"), index=False); print({c: tuple(int(v) for v in z(c, "lost", 20)) for c in SETS["seven"]}); show(a[a["operating point"].isin(["own", "eq"])], ["credited", "matched", "approach", "matched share"]); show(a[a.controller.isin(["GB-preFoG", "GB-detect"]) & a["set"].isin(["five", "three"]) & ~a["operating point"].isin(["own", "eq"])], ["matched share"])
if "sensorfree" in M:
    R = []; LAB = ("tdcsfog", "multimodal", "defog", "fogstar")
    for l, cl in (("four labelled", LAB), ("three laboratory", ("tdcsfog", "multimodal", "fogstar")), *[(c, (c,)) for c in LAB]):
        P = pool(cl); X = {c: np.load(os.path.join(GP, f"{c}_sensorfree.npz")) for c in cl}
        for n in NM:
            for k in ("controller", "steady", "proportional"):
                on = [X[c][f"{n}|{'steady' if k == 'controller' else k}|on"][0 if k == "controller" else 1] for c in cl]
                for u in RU:
                    g = (lambda s: [z(c, f"{n}|own|{u}|{s}") for c in cl]) if k == "controller" else (lambda s: [X[c][f"{n}|{k}|{u}|{s}"] for c in cl]); d = divide(P, g("z"), g("g")); R.append({"set": l, "controller": NM[n], "cue": k, "rule": u, "cue-on": 100 * np.mean(on), **{f"{a}{s}": v[i] for a, v in d.items() for i, s in enumerate(("", " lo", " hi"))}})
    R = pd.DataFrame(R); R.to_csv(os.path.join(O1, "sensor_free_cue.csv"), index=False); show(R[R.controller.isin(["GB-preFoG", "GB-detect"])], ["credited", "general", "situation", "approach"], ("set", "controller", "cue", "cue-on"))
