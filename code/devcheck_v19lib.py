import os, json
import numpy as np, pandas as pd
from scipy.stats import norm
import devcheck_replication as dr
import mx_burden as mb, mx5_anticipation as mx5
import devcheck_inflation as di
NEW = os.path.join("results_devcheck", "newref"); RF = os.path.join(NEW, "refit"); OUT = os.path.join("results_devcheck", "v19"); os.makedirs(OUT, exist_ok=True)
S = (42, 1, 2, 3, 4); N = {v: k for k, v in json.load(open(os.path.join(NEW, "names.json"))).items()}
THREE = ("tdcsfog", "daphnet", "multimodal"); FIVE = THREE + ("defog", "fogstar"); TWO = ("stanford", "abc"); TW = ("twente",); ALL = TW + FIVE + TWO
SETS = {"five": FIVE, "three": THREE, "home": ("defog",), "two further": TWO, "seven": FIVE + TWO, "five and Twente": TW + FIVE, "three and Twente": TW + THREE, "eight": ALL, "five without FoG-STAR": FIVE[:4], "three without FoG-STAR": THREE, **{c: (c,) for c in ALL if c != "defog"}}
W = {**{k: {k: 1} for k in ("H", "D*", "HGB-D", "A")}, "H - D*": {"H": 1, "D*": -1}, "HGB-D - D*": {"HGB-D": 1, "D*": -1}, "H - A": {"H": 1, "A": -1}, "H - HGB-D": {"H": 1, "HGB-D": -1}, "A - D*": {"A": 1, "D*": -1}, "target": {"A": .5, "H": .5, "D*": -.5, "HGB-D": -.5}, "learner": {"H": .5, "HGB-D": .5, "A": -.5, "D*": -.5}}
NB = 2000
EQ = os.environ.get("WEIGHT") == "cohorts"      # equal weight per cohort: every cohort total is divided by its episodes (or hours), then averaged
if EQ:                                          # tables of the two weightings are kept apart
    _csv = pd.DataFrame.to_csv
    def _to(self, path=None, *a, **k):
        if isinstance(path, str): path = os.path.join(os.path.dirname(path), "equal_" + os.path.basename(path))
        return _csv(self, path, *a, **k)
    pd.DataFrame.to_csv = _to
f1 = lambda r: f"{r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}]"
_c, _p, _w = {}, {}, {}


def const(c, tag="const"):
    if (c, tag) not in _c:
        z = np.load(os.path.join(RF, f"{c}_{tag}.npz")); _c[c, tag] = {k: z[k] for k in ("A", "H", "pc", "ep")}
    return _c[c, tag]


def raw(c, sd):
    if (c, sd) not in _p:
        z = np.load(os.path.join(RF, f"{c}_seed{sd}.npz")); _p[c, sd] = {k: z[k].astype(float) for k in z.files}
    return _p[c, sd]


def mix(c, sd, n, tag):
    if (c, sd, n, tag) not in _w:
        z = np.load(os.path.join(NEW, "cues", f"{c}_seed{sd}.npz")); _w[c, sd, n, tag] = list(zip([str(k) for k in z[f"{n}|mix|{tag}|keys"]], z[f"{n}|mix|{tag}|w"]))
    return _w[c, sd, n, tag]


def terms_file(c, sd):
    return os.path.join(NEW, "twente", "terms", f"seed{sd}.csv") if c == "twente" else os.path.join("results_devcheck", "controllers", c, f"seed{sd}", "terms_inflation.csv")


def fdmix(c, sd):
    if (c, sd, "fd") not in _w:
        T = pd.read_csv(terms_file(c, sd)); T = T[T.controller.isin(list(N.values()))]; X = {}
        for s, n in N.items():
            g = T[(T.controller == n) & (T.variant == "frontier")]; ks = list(dict.fromkeys(g["key"])); h = g[g.key == ks[0]]["hours"].sum(); X[s] = ([str(k) for k in ks], [g[g.key == k]["fd"].sum() / h for k in ks])
        lo, hi = max(min(x) for _, x in X.values()), min(max(x) for _, x in X.values()); assert hi > lo; I = {}
        for s, (ks, x) in X.items():
            I[s] = list(zip(ks, np.mean([mx5.interp_counts(x, list(np.eye(len(ks))), v) for v in np.linspace(lo, hi, 21)], axis=0)))
        _w[c, sd, "fd"] = I
    return _w[c, sd, "fd"]


def part(c, s, point, rule, seeds=S):
    n = N.get(s, s); out = 0
    for sd in seeds:
        z = raw(c, sd)
        if point == "own":
            q = z[f"{n}|burden|primary|{rule}"]
        elif point == "target10":
            q = z[f"{n}|burden|0.10|{rule}"]
        elif point == "fd":
            q = sum(w * z[f"{n}|frontier|{k}|{rule}"] for k, w in fdmix(c, sd)[s])
        elif point in ("eq", "ten"):
            q = sum(w * z[f"{n}|burden|{k}|{rule}"] for k, w in mix(c, sd, n, point))
        else:
            q = z[f"{n}|burden|{point}|{rule}"]
        out = out + q / len(seeds)
    return out


class Pool:
    def __init__(self, cl, tag="const", nb=NB, seed=2026):
        self.cl = cl; self.K = [const(c, tag) for c in cl]; self.ep = np.concatenate([k["ep"] for k in self.K]); n = len(self.ep); self.n = n; g = np.r_[0, np.cumsum([len(k["ep"]) for k in self.K])]; self.g = g
        rng = np.random.default_rng(seed); B = (np.concatenate([np.stack([np.bincount(rng.integers(0, m, m), minlength=m) for _ in range(nb)]) for m in np.diff(g)], axis=1) if EQ else np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(nb)])).astype(float); self.B = np.vstack([np.ones(n), B, 1 - np.eye(n)]); self.nb = nb; self.Z = []
        for k, a, b in zip(self.K, g[:-1], g[1:]):
            w = self.B[:, a:b]; m = len(k["pc"]); M = np.tensordot(w, k["A"], 1) + np.diag(k["pc"]); self.Z.append(np.linalg.solve(M, (w @ k["H"])[:, :, None])[:, :, 0])
        self.E = np.full(len(self.B), float(len(cl))) if EQ else self.B @ self.ep; self.den = [np.maximum(self.B[:, a:b] @ k["ep"], 1) if EQ else np.ones(len(self.B)) for k, a, b in zip(self.K, g[:-1], g[1:])]; self.cw = np.concatenate([np.full(len(k["ep"]), 1 / max(k["ep"].sum(), 1) if EQ else 1.0) for k in self.K])

    def sum(self, gs):
        return sum((self.B[:, a:b] @ np.asarray(x)) / d for x, d, a, b in zip(gs, self.den, self.g[:-1], self.g[1:]))

    def totals(self, P):
        o = self.sum([p[:, 0] for p in P]); z = 0
        for p, Z, a, b in zip(P, self.Z, self.g[:-1], self.g[1:]):
            w = self.B[:, a:b]; z = z + (w @ p[:, 1] + (Z * (w @ p[:, 2:])).sum(1)) / self.den[self.cl_index(a)]
        return o, z

    def cl_index(self, a):
        return int(np.flatnonzero(self.g[:-1] == a)[0])

    def bca(self, v):
        nb = self.nb; est, tb, jk = v[0], v[1:nb + 1], v[nb + 1:]; z0 = norm.ppf(np.clip((tb < est).mean() + 0.5 * (tb == est).mean(), 1e-6, 1 - 1e-6)); dm = jk.mean() - jk; s2 = (dm ** 2).sum(); a = (dm ** 3).sum() / (6 * s2 ** 1.5) if s2 > 0 else 0.0
        q = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in norm.ppf([0.025, 0.975])]; return float(est), float(np.quantile(tb, q[0])), float(np.quantile(tb, q[1]))

    def rates(self, P, what=("obs", "null", "diff", "share")):
        o, z = self.totals(P); E = np.maximum(self.E, 1e-9); r = {"obs": 100 * o / E, "null": 100 * z / E, "diff": 100 * (o - z) / E, "share": 100 * z / np.where(np.abs(o) < 1e-9, np.nan, o)}; return {k: self.bca(r[k]) for k in what}

    def infl(self, P, fixed=False):
        out = []
        for p, k, Z in zip(P, self.K, self.Z):
            m = len(k["pc"]); M = k["A"].sum(0) + np.diag(k["pc"]); be = np.linalg.solve(M, p[:, 2:].sum(0)); v = p[:, 0] - p[:, 1] - k["H"] @ be
            if not fixed:
                g = p[:, 2:] - np.einsum("sij,j->si", k["A"], be) - k["pc"] * be / len(p); assert np.abs(g.sum(0)).max() < 1e-3; v = v - g @ Z[0]
            out.append(v)
        return np.concatenate(out)

    def flip(self, P, mc=None, fixed=False):
        d = self.infl(P, fixed) * self.cw; r = mb.invert(d, self.ep * self.cw / 100, mc=mc or mx5.N_INV); return float(r[0]), float(r[3]), float(r[4]), float(r[2])


_pool = {}


def pool(cl, tag="const"):
    if (cl, tag) not in _pool:
        _pool[cl, tag] = Pool(cl, tag)
    return _pool[cl, tag]


def combo(cl, w, point, rule, seeds=S):
    return [sum(v * part(c, s, point, rule, seeds) for s, v in w.items()) for c in cl]
