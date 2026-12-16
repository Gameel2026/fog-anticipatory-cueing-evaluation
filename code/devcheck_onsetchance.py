import os, json
from devcheck_ctl import ARGS, np, pd, m3, m4, mb, OUTC, cohort_meta, load_cues
from devcheck_episodes import flags, weights
from devcheck_onset import shifted_labels
from devcheck_chancecorr import NAMES, NSUR, SEEDS, ci

OUT = os.path.join(os.path.dirname(OUTC), "onsetchance"); os.makedirs(OUT, exist_ok=True)
COH = ("tdcsfog", "daphnet", "multimodal")
SHIFTS = (-2, -1, 0, 1, 2)


def compute(c, seed, d):
    f = os.path.join(OUT, f"{c}_seed{seed}_d{d}.npz")
    if os.path.exists(f):
        return
    meta = cohort_meta(c); ev = m3.Ev(meta, shifted_labels(meta, d), np.arange(len(meta)))
    ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
    R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    si, esi, ns = mb._index(ev); out = {}
    for k, (n, s) in enumerate(NAMES.items()):
        q = load_cues(c, seed, n); ks = [x for x in q if x[0] == "burden"]; i, j, w = weights([q[x].mean() for x in ks], cs)
        mix = [(q[ks[i]], 1 - w), (q[ks[j]], w)]
        obs = sum(wt * flags(ev, v)[1].astype(float) for v, wt in mix)
        rng = np.random.default_rng([20261215, seed, ("tdcsfog", "daphnet", "multimodal", "defog", "fogstar").index(c), k]); nul = np.zeros(len(ev.es))
        for v, wt in mix:
            for _ in range(NSUR):
                x = R.surrogate_values(ref, v, rng)
                nul += wt * m3.timely_flags(ev, x[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok)
        out[s + "|obs"], out[s + "|null"] = obs, nul / NSUR
    out["esi"], out["hours"] = esi, np.bincount(si, minlength=ns) * 0.5 / 3600
    np.savez(f, **out)
    print(c, seed, d, "done", flush=True)


def terms(d, seeds):
    T = {}
    for c in COH:
        zs = [dict(np.load(os.path.join(OUT, f"{c}_seed{s}_d{d}.npz"))) for s in seeds]
        e = zs[0]["esi"]; ns = len(zs[0]["hours"])
        for s in NAMES.values():
            for q in ("obs", "null"):
                T.setdefault(s + q, []).append(np.mean([np.bincount(z["esi"], weights=z[s + "|" + q], minlength=ns) for z in zs], axis=0))
        T.setdefault("ep", []).append(np.bincount(e, minlength=ns).astype(float))
    T = {k: np.concatenate(v) for k, v in T.items()}; keep = T["ep"] > 0
    return {k: v[keep] for k, v in T.items()}


def summary():
    rows = []
    for d in SHIFTS:
        for sd in list(SEEDS) + ["mean"]:
            T = terms(d, SEEDS if sd == "mean" else (sd,)); ep = T["ep"] / 100
            ex = {s: T[s + "obs"] - T[s + "null"] for s in NAMES.values()}
            for lab, x, o in (("HGB-D - D* (learner)", "HGB-D", "D*"), ("H - A (learner)", "H", "A"), ("H - HGB-D (target)", "H", "HGB-D"), ("H - D*", "H", "D*")):
                a = ci(ex[x] - ex[o], ep); u = ci(T[x + "obs"] - T[o + "obs"], ep)
                rows.append({"shift_s": d * 0.5, "seed": sd, "contrast": lab, "above": a[0], "ab_lo": a[1], "ab_hi": a[2], "ab_p": a[3],
                             "apparent": u[0], "ap_lo": u[1], "ap_hi": u[2], "episodes": T["ep"].sum(), "participants": len(ep)})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "onset_shift_chance_corrected_pooled3.csv"), index=False)
    M = R[R.seed.astype(str) == "mean"].copy()
    M["v"] = [f"{a:+.2f} [{b:+.2f}, {c:+.2f}]" for a, b, c in zip(M.above, M.ab_lo, M.ab_hi)]
    pd.set_option("display.width", 250)
    print(M.pivot(index="contrast", columns="shift_s", values="v").to_string())
    S = R[R.seed.astype(str) != "mean"]
    print(S.pivot_table(index="contrast", columns="shift_s", values="above", aggfunc=["min", "max"]).round(2).to_string())


if __name__ == "__main__":
    if ARGS and ARGS[0] == "run":
        for c in COH:
            for sd in SEEDS:
                for d in SHIFTS:
                    compute(c, sd, d)
    summary()
