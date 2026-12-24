import os, json, sys
from devcheck_ctl import ARGS, np, pd, m3, m4, mx5, mb, HD, H_, D_, A_, OUTC, cohort_meta, full_ev, load_cues
from devcheck_episodes import weights
import devcheck_chancecorr as cc

OUT = os.path.join(os.path.dirname(OUTC), "fixgap"); os.makedirs(OUT, exist_ok=True)
GAPS = {"1 s": 2, "2 s": 4, "3 s": 6}
NAMES = cc.NAMES


def onset_flags(ev, bk, g):
    m = bk.copy()
    for i in range(bk.shape[1]):
        for k in range(i + 2, min(i + g + 1, bk.shape[1])):
            m[:, i + 1:k] |= (bk[:, i] & bk[:, k])[:, None]
    st = np.cumprod(m, axis=1).sum(1)
    return ev.has_pre & bk[:, 0] & (st >= 2) & (st <= m3.PRE_W) & ev.fresh(st)


def extended_ev(meta):
    ev = full_ev(meta)
    back = ev.es[:, None] - 1 - np.arange(m3.PRE_W + max(GAPS.values()))[None, :]
    ev.back = np.where(back >= ev.ea[:, None], back, -1)
    return ev


def compute(c, seed):
    f = os.path.join(OUT, f"{c}_seed{seed}.npz")
    if os.path.exists(f):
        return
    meta = cohort_meta(c); ev = extended_ev(meta); si, esi, ns = mb._index(ev)
    ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
    R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    out = {}
    for k, (n, s) in enumerate(NAMES.items()):
        q = load_cues(c, seed, n); ks = [x for x in q if x[0] == "burden"]; i, j, w = weights([q[x].mean() for x in ks], cs)
        for tag, mix in (("eq", [(q[ks[i]], 1 - w), (q[ks[j]], w)]), ("10", [(q[("burden", "0.10")], 1.0)])):
            obs = {g: np.zeros(len(ev.es)) for g in GAPS}; nul = {g: np.zeros(len(ev.es)) for g in GAPS}
            rng = np.random.default_rng([20261215, seed, cc.COH.index(c), k]) if tag == "eq" else np.random.default_rng([20261218, seed, cc.COH.index(c), k])
            for v, wt in mix:
                bk = np.where(ev.back >= 0, v[np.maximum(ev.back, 0)], False)
                for g, gw in GAPS.items():
                    obs[g] += wt * onset_flags(ev, bk, gw)
            for v, wt in mix:
                for _ in range(cc.NSUR):
                    x = R.surrogate_values(ref, v, rng)
                    bk = x[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok
                    for g, gw in GAPS.items():
                        nul[g] += wt * onset_flags(ev, bk, gw)
            for g in GAPS:
                out[f"{s}|{tag}|{g}|obs"], out[f"{s}|{tag}|{g}|null"] = obs[g], nul[g] / cc.NSUR
            out[f"{s}|{tag}|fd"] = sum(wt * mb.false_deliveries(ev, v) for v, wt in mix)
            out[f"{s}|{tag}|fog"] = sum(wt * np.bincount(si, weights=(v & ev.fog).astype(float), minlength=ns) for v, wt in mix)
            out[f"{s}|{tag}|cueon"] = sum(wt * v.mean() for v, wt in mix)
    z = cc.load(c, seed)
    for s in NAMES.values():
        out[f"check|{s}"] = np.array([np.allclose(out[f"{s}|eq|2 s|obs"], z[s + "|obs"]), np.allclose(out[f"{s}|eq|2 s|null"], z[s + "|null"])])
    out["esi"], out["hours"], out["fogw"], out["cstar"] = esi, np.bincount(si, minlength=ns) * 0.5 / 3600, np.bincount(si, weights=ev.fog.astype(float), minlength=ns), cs
    np.savez(f, **out)
    print(c, seed, "done; 2 s reproduces the saved obs/null:", {s: out[f"check|{s}"].tolist() for s in NAMES.values()}, flush=True)


def terms(tag, g, seed_set):
    T = {}
    for c in cc.COH[:3]:
        zs = [dict(np.load(os.path.join(OUT, f"{c}_seed{sd}.npz"))) for sd in seed_set]
        e = zs[0]["esi"]; ns = len(zs[0]["hours"])
        for s in NAMES.values():
            for q in ("obs", "null"):
                T.setdefault(s + q, []).append(np.mean([np.bincount(e, weights=z[f"{s}|{tag}|{g}|{q}"], minlength=ns) for z in zs], axis=0))
            T.setdefault(s + "fd", []).append(np.mean([z[f"{s}|{tag}|fd"] for z in zs], axis=0))
            T.setdefault(s + "fog", []).append(np.mean([z[f"{s}|{tag}|fog"] for z in zs], axis=0))
            T.setdefault(s + "on", []).append(np.mean([float(z[f"{s}|{tag}|cueon"]) for z in zs]) * zs[0]["hours"])
        T.setdefault("ep", []).append(np.bincount(e, minlength=ns).astype(float)); T.setdefault("hours", []).append(zs[0]["hours"]); T.setdefault("fogw", []).append(zs[0]["fogw"])
    T = {k: np.concatenate(v) for k, v in T.items()}
    keep = T["ep"] > 0
    return {k: v[keep] for k, v in T.items()}, T


def summary():
    rows = []
    for tag, gs in (("eq", list(GAPS)), ("10", ["2 s"])):
        for g in gs:
            for sd in list(cc.SEEDS) + ["mean"]:
                T, Tall = terms(tag, g, cc.SEEDS if sd == "mean" else (sd,)); ep = T["ep"] / 100
                ex = {s: T[s + "obs"] - T[s + "null"] for s in NAMES.values()}
                lev = {f"{s} timely %": 100 * T[s + "obs"].sum() / T["ep"].sum() for s in NAMES.values()}
                lev.update({f"{s} chance %": 100 * T[s + "null"].sum() / T["ep"].sum() for s in NAMES.values()})
                lev.update({f"{s} FD/h": Tall[s + "fd"].sum() / Tall["hours"].sum() for s in NAMES.values()})
                lev.update({f"{s} FoG time %": 100 * Tall[s + "fog"].sum() / Tall["fogw"].sum() for s in NAMES.values()})
                lev.update({f"{s} cue-on %": 100 * Tall[s + "on"].sum() / Tall["hours"].sum() for s in NAMES.values()})
                lev["participants"], lev["episodes"] = len(ep), T["ep"].sum()
                sc = {"eq": "equal realised cue-on", "10": "cue-on target 10%"}[tag]
                for lab, d in (("H - D*, chance-corrected", ex["H"] - ex["D*"]), ("HGB-D - D*, chance-corrected", ex["HGB-D"] - ex["D*"]),
                               ("H - HGB-D, chance-corrected", ex["H"] - ex["HGB-D"]), ("H - D*, uncorrected", T["Hobs"] - T["D*obs"])):
                    rows.append(cc.row(sc, sd, lab, d, ep, dict(lev, gap=g)))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, "fixed_target_and_merge_gap_pooled3.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R[R.seed == "mean"][["scope", "gap", "quantity", "est", "lo", "hi", "p"]].round(2).to_string(index=False))


if __name__ == "__main__":
    if ARGS[0] == "run":
        for c in ARGS[1].split(","):
            for sd in (int(x) for x in ARGS[2].split(",")):
                compute(c, sd)
    else:
        summary()
