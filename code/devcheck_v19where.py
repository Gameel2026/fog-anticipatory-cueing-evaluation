from devcheck_v19lib import *
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 900); R = []; Z = {}
for c in ALL:
    z = np.load(os.path.join(RF, f"{c}_where.npz")); Z[c] = {k: z[k] for k in z.files if k.count("|") == 4}
G = ("all", "timely", "released", "early start", "already on"); LAB = {"three_windows_6s": "Pardoel", "single_window_2s": "Naghavi"}
for l in ("five", "three", "home", "two further", "five without FoG-STAR"):
    P = pool(SETS[l])
    for pt in ("own", "eq"):
        for u in LAB:
            for g in G:
                for k in ("H", "HGB-D", "D*", "A", "H - HGB-D", "target"):
                    q = [sum(v * sum(Z[c][f"{sd}|{s}|{pt}|{u}|{g}"] for sd in S) / 5 for s, v in W[k].items()) for c in SETS[l]]; r = P.rates(q, ("obs", "null", "diff")); R.append({"set": l, "point": pt, "rule": LAB[u], "part": g, "quantity": k, **{f"{a}{b}": r[a][i] for a in r for i, b in enumerate(("", " lo", " hi"))}})
R = pd.DataFrame(R); R.to_csv(os.path.join(OUT, "published_where.csv"), index=False)
for a in ("obs", "null", "diff"):
    R[a + "_"] = [f1(x) for x in R[[a, a + " lo", a + " hi"]].to_numpy()]
Q = R[R["set"].isin(["five", "two further"]) & R.quantity.isin(["H", "HGB-D", "H - HGB-D", "target"])]; print(Q[["set", "point", "rule", "part", "quantity", "obs_", "null_", "diff_"]].to_string(index=False))
