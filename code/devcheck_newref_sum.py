import os, sys, itertools
import numpy as np, pandas as pd
OUT = os.path.join("results_devcheck", "newref"); R4 = ("timely", "single runs", "three_windows_6s", "single_window_2s")
files = sys.argv[1].split(","); Z = {}
for f in files:
    z = np.load(os.path.join(OUT, f)); Z.update({k: z[k] for k in z.files})
K = [k.split("|") for k in Z if k.count("|") == 2]; refs = [r for r in ("OLD", "A1", "A2", "B0", "B1", "B2", "B3", "B4", "B5", "C1", "C2", "D1", "D2", "D3", "D4") if any(k[2] == r for k in K)]; rng = np.random.default_rng(3)


def signs(n):
    return np.array(list(itertools.product((-1, 1), repeat=n))) if n <= 11 else np.vstack([np.ones(n), rng.choice((-1, 1), (1999, n))])


def reject(d):
    keep = np.abs(d).sum(0) > 0; d = d[:, keep]; N = d @ signs(d.shape[1]).T; o = d.sum(1, keepdims=True); return ((N >= o - 1e-9).mean(1) <= 0.05).mean(), ((N <= o + 1e-9).mean(1) <= 0.05).mean()


rows = []
for ref in refs:
    cs = [c for c in ("twente", "tdcsfog", "daphnet", "multimodal", "defog", "fogstar", "stanford", "abc") if any(k[0] == c and k[2] == ref for k in K)]
    for g in dict.fromkeys(k[1] for k in K):
        D = {c: Z[f"{c}|{g}|obs"][: len(Z[f"{c}|{g}|{ref}"])] - Z[f"{c}|{g}|{ref}"] for c in cs if f"{c}|{g}|{ref}" in Z}; n = min(len(v) for v in D.values())
        T = {c: Z[f"{c}|{g}|true"] for c in D} if g.startswith("ANT") else None
        for i, u in enumerate(R4):
            for lab, cl in [(c, [c]) for c in D] + [("all", list(D))]:
                m = n if lab == "all" else len(D[lab]); d = np.concatenate([D[c][:m, i] for c in cl], 1); E = sum(Z[f"{c}|episodes"].sum() for c in cl); x = 100 * d.sum(1) / E; up, dn = reject(d)
                rows.append({"ref": ref, "generator": g, "rule": u, "cohort": lab, "diff": x.mean(), "se": x.std() / np.sqrt(m), "reject above": up, "reject below": dn, "true": 100 * np.concatenate([T[c][:m, i] for c in cl], 1).sum(1).mean() / E if T else 0.0, "reps": m})
R = pd.DataFrame(rows); R["bias"] = R["diff"] - R["true"]; R.to_csv(os.path.join(OUT, "validation_long.csv"), index=False); pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
P = R[R.cohort == "all"]; print("bias, all cohorts together"); print(P.pivot_table(index="generator", columns=["ref", "rule"], values="bias")[refs].round(2).to_string())
N = R[~R.generator.str.startswith("ANT")]; Q = N[N.cohort != "all"]
print("\nlargest absolute bias per cohort"); print(Q.assign(a=Q.bias.abs()).pivot_table(index="cohort", columns=["ref", "rule"], values="a", aggfunc="max")[refs].round(1).to_string())
print("\nmean bias per cohort"); print(Q.pivot_table(index="cohort", columns=["ref", "rule"], values="bias")[refs].round(2).to_string())
for d in ("reject above", "reject below"):
    print("\n" + d + ", mean over generators"); print(N.pivot_table(index="cohort", columns=["ref", "rule"], values=d)[refs].round(3).to_string())
A = P[P.generator.str.startswith("ANT")]; print("\nrecovery"); print(A[["ref", "generator", "rule", "true", "diff", "bias", "reject above"]].round(2).to_string(index=False))
