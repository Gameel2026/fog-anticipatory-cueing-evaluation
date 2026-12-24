import os
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "devcheck_info.py")).read()
exec(_src[:_src.index("def null_sets(")])
matched = run_bound("matched, 1-4 s pairs", {"A": F4[PT]}, {"A": ["A"]}, {})
PT0, LAB0, PAT0, HALF0 = PT, LAB, PAT, HALF
r1 = np.random.default_rng(17)
pool_p = pd.Series(np.flatnonzero(negok)).groupby(P[negok]).apply(np.array).to_dict()
all_neg = np.flatnonzero(negok)
out = [matched]
for lab, draw in (("unmatched, same participant", lambda w: pool_p[P[w]][r1.integers(0, len(pool_p[P[w]]))]),
                  ("unmatched, any participant", lambda w: all_neg[r1.integers(0, len(all_neg))])):
    nn2 = np.array([draw(w) for w in pp], int)
    PT = np.r_[pp, nn2]; LAB = np.r_[np.ones(len(pp), bool), np.zeros(len(nn2), bool)]; PAT = np.r_[P[pp], P[pp]]
    HALF = np.array([half[p] for p in PAT])
    out.append(run_bound(lab + ", 1-4 s pairs", {"A": F4[PT]}, {"A": ["A"]}, {}))
    PT, LAB, PAT, HALF = PT0, LAB0, PAT0, HALF0
res = pd.concat(out); res.to_csv(os.path.join(OUTD, f"{cohort}__bound_unmatched.csv"), index=False); log("saved")
