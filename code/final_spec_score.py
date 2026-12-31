"""Published-specification model: home scored with the finished configurations and seeds, then all sets, equal cohort weight or episode weight (WEIGHT). usage: final_spec_score.py score | tables"""
import sys, os; A0 = sys.argv[1:]; sys.argv = sys.argv[:1] + ["none"]
import devcheck_pardoel_score as ps; from devcheck_pardoel_score import *; from devcheck_v19lib import EQ
def ready(q): p, k, sd = dp.CONF[q]; ids = np.unique(np.load(os.path.join(dp.DATA, "defog.npz"))["subj"]); return [s for s in sd if all(os.path.exists(dp.path("defog", p, s, int(i), f"n{k}")) for i in ids)]
def home(ahead):
    pr.AHEAD = ahead; pt = os.path.join(OUT, "parts" if ahead == 20 else "parts_10s"); F = Fit("defog"); y = np.load(os.path.join(dp.DATA, "defog.npz"))["y"]; np.savez(os.path.join(pt, "defog_const.npz"), **F.const())
    for q in dp.CONF:
        sd = ready(q)
        if not sd: continue
        A, M = {}, []
        for k_ in sd:
            s = cue_of("defog", q, k_); x = s > 0
            for k, v in F.parts(x).items(): A[k] = A.get(k, 0) + v / len(sd)
            M.append([[x[i & y].mean(), (~x[i & ~y]).mean(), roc_auc_score(y[i], s[i])] if (i & y).any() and (i & ~y).any() else [np.nan] * 3 for i in (F.S.subj == v for v in F.ids)])
        np.savez(os.path.join(pt, f"defog_{q}.npz"), **A, windows=np.mean(M, axis=0), seeds=sd); print(ahead, q, "seeds", sd, flush=True)
def tab(pt):
    R = []; lib.const = lambda c, tag="x": dict(np.load(os.path.join(pt, f"{c}_const.npz")))
    for l in ("five", "five without FoG-STAR", "three", "home", "two further", "seven", "tdcsfog", "daphnet", "multimodal", "fogstar", "stanford", "abc"):
        cl = SETS[l]; P = Pool.__new__(Pool); P.__init__(cl)
        for q in dp.CONF:
            if not all(os.path.exists(os.path.join(pt, f"{c}_{q}.npz")) for c in cl): continue
            Z = [np.load(os.path.join(pt, f"{c}_{q}.npz")) for c in cl]; o, m = P.totals([z["z"] for z in Z]); g = P.sum([z["g"] for z in Z]); idn = P.sum([z["identified"] for z in Z]); E = np.maximum(P.E, 1)
            def rat(a, b, f=1.):                    # ratio of two participant sums
                n = [P.B[:, i:j] @ np.asarray(z[a], float) if isinstance(a, str) else P.B[:, i:j] @ a(z) for z, i, j in zip(Z, P.g[:-1], P.g[1:])]; d = [P.B[:, i:j] @ (z[b] if isinstance(b, str) else b(z)) for z, i, j in zip(Z, P.g[:-1], P.g[1:])]; return f * (np.mean([u / np.maximum(v, 1e-9) for u, v in zip(n, d)], 0) if EQ else sum(n) / np.maximum(sum(d), 1e-9))
            wm = lambda j: rat(lambda z: np.nan_to_num(z["windows"][:, j]), lambda z: (~np.isnan(z["windows"][:, 0])).astype(float), 100.)
            V = {"credited": 100 * o / E, "general": 100 * g / E, "situation": 100 * (m - g) / E, "approach": 100 * (o - m) / E, "matched share": 100 * m / o, "approach share": 100 * (o - m) / o, "identified": 100 * idn / E, "sensitivity": wm(0), "specificity": wm(1), "AUC": wm(2), "cue-on": rat("on", "steps", 100.), "false per hour": rat("false", "steps", 18000.)}
            R.append({"set": l, "configuration": q, **{f"{k}{s}": x[i] for k, v in V.items() for x in (P.bca(v),) for i, s in enumerate(("", " lo", " hi"))}})
    return pd.DataFrame(R)
if __name__ == "__main__":
    if A0[0] == "score": Parallel(2)(delayed(home)(a) for a in (20, 50))
    else:
        for pt, nm in (("parts", ""), ("parts_10s", "_10s")):
            T = tab(os.path.join(OUT, pt)); T.to_csv(os.path.join(OUT, "configurations%s.csv" % nm), index=False)
            for k in [c for c in T.columns if c + " lo" in T]: T[k] = [f1(x) for x in T[[k, k + " lo", k + " hi"]].to_numpy()]
            print("equal weight" if EQ else "episode weight", nm); print(T[["set", "configuration"] + [c for c in T if not c.endswith((" lo", " hi")) and c not in ("set", "configuration")]].to_string())
