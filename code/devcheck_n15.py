import os, sys, time, pickle, platform
import numpy as np, sklearn, scipy
import mx3_twente as m3
import mx5_anticipation as mx5

c, seed, s = "defog", 42, int(sys.argv[1]) if len(sys.argv) > 1 else 5
parts = mx5.cohort_parts(c)
meta = parts["meta"]; y2 = meta["y2"].to_numpy(); y4 = m3.relabel(meta, y2); groups = meta["subject"].to_numpy()
eligible = meta["pos"].to_numpy() >= mx5.CTX - 1
y_pre = (y4 == 1).astype(int); ok_pre = eligible & np.isin(y4, [0, 1])
te = np.flatnonzero(groups == s); train_pat = np.unique(groups[groups != s])
old = pickle.load(open(os.path.join(mx5.OUT, c, "checkpoints", f"hgb_seed{seed}_{s}.pkl"), "rb"))
dres = pickle.load(open(parts["fold_pkl"](seed, s), "rb"))
t0 = time.time()
hoof, tr_all, htest, _ = mx5.nested_scores(parts["fit_h"], parts["X_h"], y_pre, ok_pre, groups, train_pat, te, seed)
ev_tr = m3.Ev(meta, y2, dres["tr_all"]); target = float(ev_tr.hyst(dres["oof"], *dres["th"]).mean())
hth, hon, hlead = mx5.anticipation_point(ev_tr, hoof, target)
print(f"laptop A: {platform.processor()}, numpy {np.__version__}, sklearn {sklearn.__version__}, scipy {scipy.__version__}; refit {time.time() - t0:.0f} s")
print(f"patient {s}: test max|d| {np.abs(htest - old['test_score']).max():.3g}, OOF max|d| {np.abs(hoof - old['oof']).max():.3g}, "
      f"identical test {np.array_equal(htest, old['test_score'])}, identical OOF {np.array_equal(hoof, old['oof'])}")
print(f"operating point: A {tuple(float(v) for v in hth)} vs B {old['th']}; same {tuple(float(v) for v in hth) == tuple(old['th'])}")
