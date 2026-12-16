import os
from devcheck_ctl import np, pd, mx5, mb, HD, H_, D_, A_, OUTC, cohort_meta, full_ev, load_cues, pivot, eq_terms, at_support, support, ep_hours

NAMES = (D_, HD, H_, A_)
PAIRS = ((H_, D_), (H_, HD), (H_, A_), (HD, D_), (A_, D_))
POOL = ("twente", "tdcsfog", "daphnet", "multimodal")
CS = ("twente", "tdcsfog", "daphnet", "multimodal", "fogstar")
BK = ("primary", "T2-3", "T2+3")


def fog_mask(ev):
    d = np.zeros(ev.n + 1, int); np.add.at(d, ev.es, 1); np.add.at(d, ev.ee, -1)
    return np.cumsum(d)[:-1] > 0


def add_fog(T, c, seed, src, names=None):
    ev = full_ev(cohort_meta(c)); fog = fog_mask(ev); i = np.searchsorted(ev.subjects, ev.subj); tot = np.bincount(i[fog], minlength=len(ev.subjects)).astype(float)
    T = T.copy(); T["fog_on"], T["fog_windows"] = np.nan, np.nan
    for n in names or T.controller.unique():
        for (v, k), q in src(c, seed, n).items():
            m = (T.controller == n) & (T.variant == v) & (T["key"] == k)
            if m.any():
                assert np.array_equal(T.loc[m, "subject"], ev.subjects)
                T.loc[m, "fog_on"] = np.bincount(i[fog & q], minlength=len(ev.subjects)).astype(float); T.loc[m, "fog_windows"] = tot
    assert T.fog_on.notna().all()
    return T


def levels(T, n, how, names):
    if how == "equal cue-on":
        a = eq_terms(T, n); _, on = pivot(T, n, "burden", "on_windows"); _, w = pivot(T, n, "burden", "windows"); xs = [p.sum() / q.sum() for p, q in zip(on, w)]
        a["fog_on"] = mx5.interp_counts(xs, pivot(T, n, "burden", "fog_on")[1], float(T["c_star"].iloc[0]))
        return a
    xs, lo, hi = support(T, names)
    if hi < lo:
        return None
    a = at_support(T, n, xs[n], lo, hi); g = np.linspace(lo, hi, 21) if hi > lo else np.array([lo])
    a["fog_on"] = np.mean([mx5.interp_counts(xs[n], pivot(T, n, "frontier", "fog_on")[1], x) for x in g], axis=0)
    return a


def fogw(T):
    return pivot(T, T.controller.iloc[0], "burden", "fog_windows")[1][0]


def contrast(Ts, x, o, how, names=None):
    z = {k: [] for k in ("t", "g", "f", "c", "ep", "fw", "hr", "w")}
    for T in Ts:
        e, h = ep_hours(T); a, b = levels(T, x, how, names or (x, o)), levels(T, o, how, names or (x, o))
        if a is None:
            return None
        z["t"].append(a["timely_lead1"] - b["timely_lead1"]); z["g"].append(a["fog_on"] - b["fog_on"]); z["f"].append(a["fd"] - b["fd"]); z["c"].append(a["on_windows"] - b["on_windows"])
        z["ep"].append(e); z["fw"].append(fogw(T)); z["hr"].append(h); z["w"].append(h * 7200)
    z = {k: np.concatenate(v) for k, v in z.items()}; out = {}
    for k, num, den in (("timely", "t", z["ep"] / 100), ("fogtime", "g", z["fw"] / 100), ("fd", "f", z["hr"]), ("cue_on", "c", z["w"] / 100)):
        r = mb.invert(z[num], den, mc=mx5.N_INV); out.update({k: r[0], f"{k}_lo": r[3], f"{k}_hi": r[4], f"{k}_p": r[2]})
    out["flag"] = bool(out["timely"] > 0 and out["fogtime_hi"] < 0)
    return out


def load(c, seed=42, extra=()):
    d = os.path.join(OUTC, c, f"seed{seed}"); T = pd.concat([pd.read_csv(os.path.join(d, f"terms_{k}.csv")) for k in ("base",) + tuple(extra)], ignore_index=True)
    T = T[T.controller.isin(NAMES) | T.controller.str.endswith("capped")].reset_index(drop=True)
    return add_fog(T, c, seed, load_cues)


def fmt(r, k):
    return f"{r[k]:+.1f} [{r[k + '_lo']:+.1f}, {r[k + '_hi']:+.1f}] p{r[k + '_p']:.3f}"


if __name__ == "__main__":
    Ts = {c: load(c) for c in CS}; lev, con = [], []
    for c, T in Ts.items():
        e, h = ep_hours(T); fw = fogw(T)
        for how in ("equal cue-on", "matched FD"):
            for n in NAMES:
                a = levels(T, n, how, (D_, HD, H_)) if n != A_ else levels(T, n, how, NAMES)
                if a is not None:
                    lev.append({"cohort": c, "how": how, "controller": n, "timely": 100 * a["timely_lead1"].sum() / e.sum(), "fog_time": 100 * a["fog_on"].sum() / fw.sum(), "coverage": 100 * a["detected"].sum() / e.sum(), "fd": a["fd"].sum() / h.sum(), "cue_on": 100 * a["on_windows"].sum() / (7200 * h.sum())})
    three = (D_, HD, H_)
    for sc, cs in [("pooled", POOL)] + [(c, (c,)) for c in CS]:
        for how in ("matched FD", "equal cue-on"):
            for x, o in PAIRS:
                names = three if how == "matched FD" and A_ not in (x, o) else None
                r = contrast([Ts[c] for c in cs], x, o, how, names)
                con.append({"scope": sc, "how": how, "contrast": f"{x[:5]} - {o[:5]}", "x": x, "o": o, **({"note": "no common FD support"} if r is None else r)})
    L, C = pd.DataFrame(lev), pd.DataFrame(con); L.to_csv(os.path.join(OUTC, "guard_levels_seed42.csv"), index=False); C.to_csv(os.path.join(OUTC, "guard_contrasts_seed42.csv"), index=False)
    print(L.round(1).to_string(index=False)); G = C[C.timely.notna()]
    print(pd.DataFrame({"scope": G.scope, "how": G.how, "contrast": G.contrast, **{k: [fmt(r, k) for _, r in G.iterrows()] for k in ("timely", "fogtime", "cue_on")}, "flag": G.flag}).to_string(index=False))
