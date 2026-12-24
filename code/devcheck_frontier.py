import os, json, time
from devcheck_ctl import ARGS, np, pd, m3, m4, mx5, mb, HD, H_, D_, A_, OUTC, cohort_meta, full_ev, load_cues, cue_path
from devcheck_episodes import flags
import devcheck_chancecorr as cc

OUT = os.path.join(os.path.dirname(OUTC), "frontier"); os.makedirs(OUT, exist_ok=True)
COH3 = cc.COH[:3]
KEYS = ["primary", "d_target", "0.05", "0.10", "0.15", "0.20", "0.30", "0.40", "0.50"] + [f"T2{s}{k}" for s in "-+" for k in ((5, 4, 3, 2, 1) if s == "-" else (1, 2, 3, 4, 5))]
CTL = {D_: "D*", HD: "HGB-D", H_: "H", A_: "A",
       "Selected hybrid": "Selected hybrid", "Fusion (mean or max)": "Fusion", "Start-sustain": "Start-sustain", "H with off-delay": "H with off-delay",
       "Hybrid (H + HGB-D)": "Hybrid (H + HGB-D)", "Hybrid mean": "Hybrid mean", "Hybrid max": "Hybrid max",
       "H-soft": "H-soft", "HGB-D-soft": "HGB-D-soft", "H-wide": "H-wide",
       "Stacked H + HGB-D": "Stacked", "Stacked H + HGB-D (Pre-FoG = FoG weight)": "Stacked (equal weight)"}
GRID = (5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0)


def compute(c, seed):
    f = os.path.join(OUT, f"{c}_seed{seed}.npz")
    if os.path.exists(f):
        return
    t0 = time.time()
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
    R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    out = {}
    for k, (n, s) in enumerate(CTL.items()):
        if not os.path.exists(cue_path(c, seed, n)):
            continue
        q = load_cues(c, seed, n)
        for j, key in enumerate(KEYS):
            v = q[("burden", key)]
            obs = flags(ev, v)[1].astype(float)
            rng = np.random.default_rng([20261220, seed, cc.COH.index(c), k, j]); nul = np.zeros(len(ev.es))
            for _ in range(cc.NSUR):
                x = R.surrogate_values(ref, v, rng)
                nul += m3.timely_flags(ev, x[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok)
            out[f"{s}|{key}|obs"], out[f"{s}|{key}|null"] = obs, nul / cc.NSUR
            out[f"{s}|{key}|fd"] = mb.false_deliveries(ev, v)
            out[f"{s}|{key}|fog"] = np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns)
            out[f"{s}|{key}|cueon"] = np.bincount(si, weights=v.astype(float), minlength=ns)
        print(f"{c} seed {seed} {s}: {time.time() - t0:.0f} s", flush=True)
    out["esi"], out["hours"], out["fogw"] = esi, np.bincount(si, minlength=ns) * 0.5 / 3600, np.bincount(si, weights=ev.fog.astype(float), minlength=ns)
    np.savez(f, **out)
    chk = {}
    for s in ("D*", "HGB-D", "H", "A"):
        T = pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"))
        g = T[(T.controller == [n for n, x in CTL.items() if x == s][0]) & (T.variant == "burden") & (T.key == "primary")]
        chk[s] = (abs(out[f"{s}|primary|obs"].sum() - g.timely_lead1.sum()) < 1e-9, abs(out[f"{s}|primary|fd"].sum() - g.fd.sum()) < 1e-9)
    print(c, seed, "done; primary timely and FD reproduce terms_base:", chk, flush=True)


def ctl_seeds(s):
    return [sd for sd in cc.SEEDS if all(os.path.exists(os.path.join(OUT, f"{c}_seed{sd}.npz")) and f"{s}|primary|obs" in np.load(os.path.join(OUT, f"{c}_seed{sd}.npz")).files for c in COH3)]


def load_set(s, seeds, cohorts):
    P = []
    for c in cohorts:
        zs = [np.load(os.path.join(OUT, f"{c}_seed{sd}.npz")) for sd in seeds]
        e = zs[0]["esi"]; ns = len(zs[0]["hours"]); h = zs[0]["hours"]; fw = zs[0]["fogw"]; ep = np.bincount(e, minlength=ns).astype(float)
        d = {"ep": ep, "hours": h, "fogw": fw}
        for key in KEYS:
            d[key] = {q: np.mean([np.bincount(e, weights=z[f"{s}|{key}|{q}"], minlength=ns) if q in ("obs", "null") else z[f"{s}|{key}|{q}"] for z in zs], axis=0)
                      for q in ("obs", "null", "fd", "fog", "cueon")}
        P.append(d)
    return P


def levels(s, seeds, cohorts):
    P = load_set(s, seeds, cohorts); rows = []
    ep = sum(p["ep"].sum() for p in P); h = sum(p["hours"].sum() for p in P); fw = sum(p["fogw"].sum() for p in P)
    for key in KEYS:
        o = sum(p[key]["obs"].sum() for p in P); n = sum(p[key]["null"].sum() for p in P)
        rows.append({"controller": s, "seeds": "+".join(map(str, seeds)), "cohorts": "+".join(cohorts), "target": key,
                     "FD/h": sum(p[key]["fd"].sum() for p in P) / h, "timely %": 100 * o / ep, "chance %": 100 * n / ep, "above chance %": 100 * (o - n) / ep,
                     "FoG time %": 100 * sum(p[key]["fog"].sum() for p in P) / fw, "cue-on %": 100 * sum(p[key]["cueon"].sum() for p in P) * 0.5 / 3600 / h})
    return rows


def at_fd(P, x, mode):
    if mode == "pooled curve":
        h = sum(p["hours"].sum() for p in P); xs = [sum(p[k]["fd"].sum() for p in P) / h for k in KEYS]
        a = mx5.interp_counts(xs, [np.concatenate([p[k]["obs"] - p[k]["null"] for p in P]) for k in KEYS], x)
        f = mx5.interp_counts(xs, [np.concatenate([p[k]["fog"] for p in P]) for k in KEYS], x)
        return a, f, min(xs) <= x <= max(xs)
    a, f, inside = [], [], True
    for p in P:
        xs = [p[k]["fd"].sum() / p["hours"].sum() for k in KEYS]
        inside &= min(xs) <= x <= max(xs)
        a.append(mx5.interp_counts(xs, [p[k]["obs"] - p[k]["null"] for k in KEYS], x)); f.append(mx5.interp_counts(xs, [p[k]["fog"] for k in KEYS], x))
    return np.concatenate(a), np.concatenate(f), inside


def summary():
    names = list(CTL.values()); lev, cmp_ = [], []
    sets = {s: ctl_seeds(s) for s in names}
    for s in names:
        if sets[s]:
            lev += levels(s, sets[s], COH3)
        elif os.path.exists(os.path.join(OUT, "tdcsfog_seed42.npz")) and f"{s}|primary|obs" in np.load(os.path.join(OUT, "tdcsfog_seed42.npz")).files:
            lev += levels(s, [42], ("tdcsfog",))
    L = pd.DataFrame(lev); L.to_csv(os.path.join(OUTC, "frontier_19targets_pooled3.csv"), index=False)
    ep_of = lambda P: np.concatenate([p["ep"] for p in P])
    def compare(a, b, seeds, cohorts):
        Pa, Pb = load_set(a, seeds, cohorts), load_set(b, seeds, cohorts); ep = ep_of(Pa); keep = ep > 0
        fw = np.concatenate([p["fogw"] for p in Pa]).sum()
        for mode in ("pooled curve", "per-cohort curve"):
            for x in GRID:
                da, fa, ia = at_fd(Pa, x, mode); db, fb, ib = at_fd(Pb, x, mode)
                r = cc.ci((da - db)[keep], ep[keep] / 100)
                cmp_.append({"x": a, "o": b, "seeds": "+".join(map(str, seeds)), "cohorts": "+".join(cohorts), "matching": mode, "FD/h": x,
                             "x above chance %": 100 * da[keep].sum() / ep[keep].sum(), "o above chance %": 100 * db[keep].sum() / ep[keep].sum(),
                             "difference pp": r[0], "lo": r[1], "hi": r[2], "p": r[3], "x FoG time %": 100 * fa.sum() / fw, "o FoG time %": 100 * fb.sum() / fw,
                             "inside both ranges": bool(ia and ib), "participants": int(keep.sum())})
    five = [s for s in names if len(sets[s]) == 5]
    compare("H", "HGB-D", list(cc.SEEDS), COH3)
    for s in names:
        if s in ("H", "HGB-D"):
            continue
        if s in five:
            sd, co = list(cc.SEEDS), COH3
        elif 42 in sets[s]:
            sd, co = [42], COH3
        elif s in set(L.controller):
            sd, co = [42], ("tdcsfog",)
        else:
            continue
        for o in ("H", "HGB-D"):
            compare(s, o, sd, co)
    compare("H", "HGB-D", [42], COH3); compare("H", "HGB-D", [42], ("tdcsfog",))
    C = pd.DataFrame(cmp_); C.to_csv(os.path.join(OUTC, "frontier_matched_fd_pooled3.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(L.round(2).to_string(index=False)); print(C.round(2).to_string(index=False))


if __name__ == "__main__":
    if ARGS[0] == "run":
        for c in ARGS[1].split(","):
            for sd in (int(x) for x in ARGS[2].split(",")):
                compute(c, sd)
    else:
        summary()
