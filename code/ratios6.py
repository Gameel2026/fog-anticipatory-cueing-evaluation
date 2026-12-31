"""Learner and target ratios over six cohorts (Twente included) and by cohort, equal cue-on time. WEIGHT=cohorts: ratio of the mean cohort rates."""
import sys; sys.argv = sys.argv[:1]
from devcheck_v19lib import *
import devcheck_v20main as vm, devcheck_bca as bc
TWP = os.path.join(NEW, "twente", "patient_units"); G = {}
def units(c, s):
    if (c, s) not in G:
        if c == "twente":
            q = [np.load(os.path.join(TWP, f"{c}_seed{x}.npz")) for x in S]; m = lambda k: np.mean([z[k] for z in q], axis=0); G[c, s] = (m(f"equal|{s}|fd"), m("hours"), m(f"equal|{s}|fogon"), m("fog"))
        else:
            b = vm.z(c, f"{s}|main|eq|burden"); G[c, s] = (b[:, 0], vm.z(c, "hours"), b[:, 1], vm.z(c, "fog"))
    return G[c, s]
R = []; X = {"six": TW + FIVE, "five": FIVE, "without Twente and tdcsfog": ("daphnet", "multimodal", "defog", "fogstar"), "home": ("defog",), "three": ("tdcsfog","daphnet","multimodal"), "two further": ("stanford","abc"), **{c: (c,) for c in ALL if c != "defog"}}
for l, cl in X.items():
    co = np.repeat(np.arange(len(cl)), [len(units(c, "H")[0]) for c in cl]); n = len(co); ix = [np.flatnonzero(co == i) for i in range(len(cl))]; rng = np.random.default_rng(2026); B = [np.concatenate([rng.choice(j, len(j)) for j in ix]) if EQ else rng.integers(0, n, n) for _ in range(2000)]
    g = lambda s: [np.concatenate([units(c, s)[k] for c in cl]) for k in range(4)]; rate = (lambda x, d, i: np.mean(np.bincount(co[i], x[i], len(cl)) / np.maximum(np.bincount(co[i], d[i], len(cl)), 1e-9))) if EQ else (lambda x, d, i: x[i].sum() / max(d[i].sum(), 1e-9))
    for a, b in (("H", "A"), ("HGB-D", "D*"), ("H", "HGB-D"), ("A", "D*")):
        x, h, u, f = g(a); y, _, v, _ = g(b); r = bc.bca(lambda i: rate(x, h, i) / max(rate(y, h, i), 1e-9), B, n); q = bc.bca(lambda i: 100 * rate(u - v, f, i), B, n); d = bc.bca(lambda i: rate(x - y, h, i), B, n)
        R.append({"set": l, "contrast": f"{a} / {b}", "participants": n, "ratio": r[0], "lo": r[3], "hi": r[4], "fog pp": q[0], "fog lo": q[3], "fog hi": q[4], "cues/h diff": d[0], "d lo": d[3], "d hi": d[4], "rate a": rate(x, h, np.arange(n)), "rate b": rate(y, h, np.arange(n))})
R = pd.DataFrame(R); R.to_csv("results_devcheck/v20/six_ratios.csv", index=False); print(R.round(2).to_string(index=False))
