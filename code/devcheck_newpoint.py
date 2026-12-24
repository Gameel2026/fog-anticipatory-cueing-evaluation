import os, sys
M = sys.argv[1]; sys.argv = [sys.argv[0], "none"]
import runpy, numpy as np, pandas as pd
src = open("devcheck_newextra.py").read().rsplit("\n{", 1)[0].replace("MODE = sys.argv[1]; sys.argv = sys.argv[:1]", ""); exec(compile(src, "devcheck_newextra.py", "exec"))
RL = ("timely", "single runs", "three_windows_6s", "single_window_2s"); T = {}
for c in EIGHT:
    e, ns, _ = idx(c); T[c, "ep"] = np.bincount(e, minlength=ns).astype(float)
    for s, n in N.items():
        for u in RL:
            for w in ("obs", "null"):
                a = []
                for sd in S:
                    z = cue(c, sd); m = [("0.10", 1.0)] if M == "target10" else list(zip(z[f"{n}|mix|{M}|keys"], z[f"{n}|mix|{M}|w"])); a.append(np.bincount(e, weights=sum(v * z[f"{n}|burden|{k}|{u}|{w}"].astype(float) for k, v in m), minlength=ns))
                T[c, s, u, w] = np.mean(a, axis=0)
R = []
for u in RL:
    for l in ("four laboratory", "original six", "two further", "eight", "home", "three laboratory"):
        cl = SETS[l]; E = np.concatenate([T[c, "ep"] for c in cl])
        for k in ("H", "D*", "HGB-D", "A", "H - D*", "HGB-D - D*", "H - HGB-D", "target", "learner"):
            o, z = (np.concatenate([sum(v * T[c, s, u, q] for s, v in W[k].items()) for c in cl]) for q in ("obs", "null")); R.append({"point": M, "rule": u, "set": l, "quantity": k, "credited": f(boot(o, E)), "chance": round(100 * z.sum() / E.sum(), 1), "difference": f(boot(o - z, E))})
R = pd.DataFrame(R); R.to_csv(os.path.join(TAB, f"rules_at_{M}.csv"), index=False); print(R[R.quantity.isin(["H", "HGB-D", "H - HGB-D", "target", "learner", "H - D*"])].to_string(index=False))
