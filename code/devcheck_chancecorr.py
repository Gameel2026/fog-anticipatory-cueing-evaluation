import os, json
from devcheck_ctl import ARGS, np, pd, m3, m4, mx5, mb, HD, H_, D_, A_, OUTC, cohort_meta, full_ev, load_cues
from devcheck_episodes import flags, weights

OUT = os.path.join(os.path.dirname(OUTC), "chancecorr"); os.makedirs(OUT, exist_ok=True)
SEEDS = (42, 1, 2, 3, 4)
COH = ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar")
NAMES = {D_: "D*", HD: "HGB-D", H_: "H", A_: "A"}
NSUR = int(os.environ.get("NSUR", "1000"))


def compute(c, seed):
    f = os.path.join(OUT, f"{c}_seed{seed}.npz")
    if os.path.exists(f):
        return
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
    R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    out = {}
    for k, (n, s) in enumerate(NAMES.items()):
        q = load_cues(c, seed, n); ks = [x for x in q if x[0] == "burden"]; i, j, w = weights([q[x].mean() for x in ks], cs)
        mix = [(q[ks[i]], 1 - w), (q[ks[j]], w)]
        obs = sum(wt * flags(ev, v)[1].astype(float) for v, wt in mix)
        rng = np.random.default_rng([20261215, seed, COH.index(c), k]); nul = np.zeros(len(ev.es))
        for v, wt in mix:
            for _ in range(NSUR):
                x = R.surrogate_values(ref, v, rng)
                nul += wt * m3.timely_flags(ev, x[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok)
        nul /= NSUR
        dl = 0.0
        for v, wt in mix:
            d = ev.deliveries(v, mb.GAP_W); st = d & ~(np.r_[False, d[:-1]] & ~ev.first)
            dl = dl + wt * np.bincount(si, weights=st.astype(float), minlength=ns)
        out[s + "|obs"], out[s + "|null"], out[s + "|deliv"] = obs, nul, dl
        out[s + "|fd"] = sum(wt * mb.false_deliveries(ev, v) for v, wt in mix)
        out[s + "|cueon"] = sum(wt * v.mean() for v, wt in mix)
    out["esi"], out["hours"], out["ftype"], out["ref"], out["cstar"] = esi, np.bincount(si, minlength=ns) * 0.5 / 3600, ev.ftype[ev.es], ref, cs
    np.savez(f, **out)
    print(c, seed, ref, "done", flush=True)


def fogx(c, seed):
    f = os.path.join(OUT, f"{c}_seed{seed}_fog.npz")
    if os.path.exists(f):
        return
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev)
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    out = {"fogw": np.bincount(si, weights=ev.fog.astype(float), minlength=ns)}
    for n, s in NAMES.items():
        q = load_cues(c, seed, n); ks = [x for x in q if x[0] == "burden"]; i, j, w = weights([q[x].mean() for x in ks], cs)
        out[s] = sum(wt * np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns) for v, wt in ((q[ks[i]], 1 - w), (q[ks[j]], w)))
    np.savez(f, **out)


def by_cohort():
    rows = []
    for c in COH + ("pooled3",):
        cl = COH[:3] if c == "pooled3" else (c,)
        for sd in list(SEEDS) + ["mean"]:
            T, Tall = terms(cl, sd); ep = T["ep"] / 100
            sds = SEEDS if sd == "mean" else (sd,)
            fw = np.concatenate([np.load(os.path.join(OUT, f"{x}_seed{SEEDS[0]}_fog.npz"))["fogw"] for x in cl])
            fo = {s: np.concatenate([np.mean([np.load(os.path.join(OUT, f"{x}_seed{d}_fog.npz"))[s] for d in sds], axis=0) for x in cl]) for s in NAMES.values()}
            u = ci(T["Hobs"] - T["D*obs"], ep); a = ci((T["Hobs"] - T["Hnull"]) - (T["D*obs"] - T["D*null"]), ep); g = ci(fo["H"] - fo["D*"], fw / 100)
            rows.append({"cohort": c, "seed": sd, "uncorrected": u[0], "u_lo": u[1], "u_hi": u[2], "u_p": u[3], "above chance": a[0], "a_lo": a[1], "a_hi": a[2], "a_p": a[3],
                         "chance-expected": u[0] - a[0], "FoG time pp": g[0], "g_lo": g[1], "g_hi": g[2],
                         "H FoG time %": 100 * fo["H"].sum() / fw.sum(), "D* FoG time %": 100 * fo["D*"].sum() / fw.sum(),
                         "H - D* deliveries/h": (Tall["Hdeliv"] - Tall["D*deliv"]).sum() / Tall["hours"].sum(), "reference": "" if c == "pooled3" else str(load(c, SEEDS[0])["ref"])})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "equal_cueon_chance_corrected_by_cohort.csv"), index=False)
    print(R.round(2).to_string(index=False))


def load(c, seed):
    return dict(np.load(os.path.join(OUT, f"{c}_seed{seed}.npz"), allow_pickle=True))


def per_part(z, s, q, m=None):
    e = z["esi"]; ns = len(z["hours"]); m = np.ones(len(e), bool) if m is None else m
    return np.bincount(e[m], weights=z[s + "|" + q][m], minlength=ns)


def terms(cohorts, seed, m_fn=None):
    T = {}
    for c in cohorts:
        zs = [load(c, sd) for sd in (SEEDS if seed == "mean" else (seed,))]
        m = None if m_fn is None else m_fn(zs[0])
        for s in NAMES.values():
            for q in ("obs", "null"):
                T.setdefault(s + q, []).append(np.mean([per_part(z, s, q, m) for z in zs], axis=0))
            T.setdefault(s + "deliv", []).append(np.mean([z[s + "|deliv"] for z in zs], axis=0))
            T.setdefault(s + "fd", []).append(np.mean([z[s + "|fd"] for z in zs], axis=0))
        z = zs[0]; e = z["esi"]; mm = np.ones(len(e), bool) if m is None else m
        T.setdefault("ep", []).append(np.bincount(e[mm], minlength=len(z["hours"])).astype(float)); T.setdefault("hours", []).append(z["hours"])
    T = {k: np.concatenate(v) for k, v in T.items()}
    keep = T["ep"] > 0
    return {k: v[keep] for k, v in T.items()}, T


def ci(d, den):
    r = mb.invert(d, den, mc=mx5.N_INV)
    return r[0], r[3], r[4], r[2]


def row(scope, seed, lab, d, den, extra=None):
    e, lo, hi, p = ci(d, den)
    r = {"scope": scope, "seed": seed, "quantity": lab, "est": e, "lo": lo, "hi": hi, "p": p}
    r.update(extra or {}); return r


def summary():
    rows = []
    sets = {"3 cohorts (tdcsfog, DAPHNET, Multimodal)": COH[:3], "4 cohorts (+ defog, as Fig. 2)": COH[:4]}
    for scope, cohorts in sets.items():
        for sd in list(SEEDS) + ["mean"]:
            T, Tall = terms(cohorts, sd); ep = T["ep"] / 100
            ex = {s: T[s + "obs"] - T[s + "null"] for s in NAMES.values()}
            lev = {f"{s} timely %": 100 * T[s + "obs"].sum() / T["ep"].sum() for s in NAMES.values()}
            lev.update({f"{s} chance %": 100 * T[s + "null"].sum() / T["ep"].sum() for s in NAMES.values()})
            lev.update({f"{s} deliveries/h": Tall[s + "deliv"].sum() / Tall["hours"].sum() for s in NAMES.values()})
            lev["participants"], lev["episodes"] = len(ep), T["ep"].sum()
            rows.append(row(scope, sd, "H - D*, uncorrected", T["Hobs"] - T["D*obs"], ep, lev))
            rows.append(row(scope, sd, "H - D*, chance-expected", T["Hnull"] - T["D*null"], ep))
            rows.append(row(scope, sd, "H - D*, chance-corrected", ex["H"] - ex["D*"], ep))
            rows.append(row(scope, sd, "H - HGB-D, chance-corrected", ex["H"] - ex["HGB-D"], ep))
            rows.append(row(scope, sd, "HGB-D - D*, chance-corrected", ex["HGB-D"] - ex["D*"], ep))
            rows.append(row(scope, sd, "H - A, chance-corrected", ex["H"] - ex["A"], ep))
            for s in NAMES.values():
                rows.append(row(scope, sd, f"{s} - chance", ex[s], ep))
            rows.append(row(scope, sd, "H - D*, deliveries/h", Tall["Hdeliv"] - Tall["D*deliv"], Tall["hours"]))
            rows.append(row(scope, sd, "H - D*, false deliveries/h", Tall["Hfd"] - Tall["D*fd"], Tall["hours"]))
    for sd in list(SEEDS) + ["mean"]:
        T, _ = terms(("tdcsfog",), sd, lambda z: z["ftype"] == 0); ep = T["ep"] / 100
        ex = {s: T[s + "obs"] - T[s + "null"] for s in NAMES.values()}
        lev = {f"{s} timely %": 100 * T[s + "obs"].sum() / T["ep"].sum() for s in NAMES.values()}
        lev.update({f"{s} chance %": 100 * T[s + "null"].sum() / T["ep"].sum() for s in NAMES.values()}); lev["participants"], lev["episodes"] = len(ep), T["ep"].sum()
        sc = "tdcsfog start hesitation"
        rows.append(row(sc, sd, "H - HGB-D, uncorrected", T["Hobs"] - T["HGB-Dobs"], ep, lev))
        rows.append(row(sc, sd, "H - HGB-D, chance-corrected", ex["H"] - ex["HGB-D"], ep))
        rows.append(row(sc, sd, "H - D*, uncorrected", T["Hobs"] - T["D*obs"], ep))
        rows.append(row(sc, sd, "H - D*, chance-corrected", ex["H"] - ex["D*"], ep))
        for s in NAMES.values():
            rows.append(row(sc, sd, f"{s} - chance", ex[s], ep))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "equal_cueon_chance_corrected.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(R[["scope", "seed", "quantity", "est", "lo", "hi", "p"]].round(3).to_string(index=False))
    L = R[R.quantity.str.endswith("uncorrected")].dropna(axis=1, how="all"); print(L.drop(columns=["quantity", "est", "lo", "hi", "p"]).round(2).to_string(index=False))


if __name__ == "__main__":
    if ARGS[0] == "run":
        for c in COH:
            for sd in SEEDS:
                compute(c, sd); fogx(c, sd)
    if ARGS[0] == "cohort":
        by_cohort()
    else:
        summary()
