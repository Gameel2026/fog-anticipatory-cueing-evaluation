import os, sys, json, glob
AR = sys.argv[1:]; sys.argv = [sys.argv[0], "none"]
import numpy as np, pandas as pd
import devcheck_replication as dr
import mx3_twente as m3, mx4_reeval as m4, mx_burden as mb
from devcheck_ctl import cohort_meta, full_ev, load_cues, OUTC, D_, HD, H_, A_
from devcheck_episodes import weights, flags
OUT = os.path.join("results_devcheck", "patient_units"); os.makedirs(OUT, exist_ok=True)
CT = {"D*": D_, "HGB-D": HD, "A": A_, "H": H_}; SEEDS = (42, 1, 2, 3, 4)
GROUPS = {"laboratory, three screened": ("tdcsfog", "daphnet", "multimodal"), "laboratory, four original": ("tdcsfog", "daphnet", "multimodal", "fogstar"), "home (defog)": ("defog",), "laboratory, two further": ("stanford", "abc")}
POINTS = ("equal", "ten")


def compute(c, sd):
    f = os.path.join(OUT, f"{c}_seed{sd}.npz")
    if os.path.exists(f):
        return
    meta = cohort_meta(c); ev = full_ev(meta); si, esi, ns = mb._index(ev); fog = ev.fog.astype(bool)
    ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
    R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{sd}", "terms_base.csv"), nrows=1)["c_star"].iloc[0]); o = {}
    for k, (s, n) in enumerate(CT.items()):
        q = load_cues(c, sd, n); ks = [x for x in q if x[0] == "burden"]
        for pt, x0 in (("equal", cs), ("ten", 0.10)):
            i, j, w = weights([q[x].mean() for x in ks], x0); mix = [(q[ks[i]], 1 - w), (q[ks[j]], w)]; K = f"{pt}|{s}|"
            bc = lambda a: np.bincount(si, weights=np.asarray(a, float), minlength=ns)
            o[K + "obs"] = np.bincount(esi, weights=sum(wt * flags(ev, v)[1].astype(float) for v, wt in mix), minlength=ns)
            o[K + "fd"] = sum(wt * mb.false_deliveries(ev, v) for v, wt in mix)
            o[K + "fogon"] = bc(sum(wt * (v & fog) for v, wt in mix)); o[K + "nonfogon"] = bc(sum(wt * (v & ~fog) for v, wt in mix)); o[K + "on"] = bc(sum(wt * v for v, wt in mix))
            if pt == "equal":
                z = np.load(os.path.join("results_devcheck", "chancecorr", f"{c}_seed{sd}.npz"), allow_pickle=True)
                assert np.allclose(np.bincount(esi, weights=z[s + "|obs"], minlength=ns), o[K + "obs"]) and np.allclose(z[s + "|fd"], o[K + "fd"])
                o[K + "null"] = np.bincount(esi, weights=z[s + "|null"], minlength=ns)
            else:
                rng = np.random.default_rng([20261224, sd, list(CT).index(s)]); nul = np.zeros(len(ev.es)); N = 1000
                for v, wt in mix:
                    if wt > 0:
                        for _ in range(N):
                            x = R.surrogate_values(ref, v, rng); nul += wt * m3.timely_flags(ev, x[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok) / N
                o[K + "null"] = np.bincount(esi, weights=nul, minlength=ns)
    o["ep"], o["hours"], o["fog"], o["n"] = np.bincount(esi, minlength=ns).astype(float), np.bincount(si, minlength=ns) * 0.5 / 3600, np.bincount(si, weights=fog.astype(float), minlength=ns), np.bincount(si, minlength=ns).astype(float)
    np.savez(f, **o); print(c, sd, "done", flush=True)


def summary():
    import devcheck_bca as bc
    rows = []
    for g, cl in list(GROUPS.items()) + [(c, (c,)) for c in ("tdcsfog", "daphnet", "multimodal", "fogstar", "stanford", "abc")]:
        Z = {}
        for c in cl:
            zs = [np.load(os.path.join(OUT, f"{c}_seed{s}.npz")) for s in SEEDS]
            for k in zs[0].files:
                Z.setdefault(k, []).append(np.mean([z[k] for z in zs], axis=0))
        Z = {k: np.concatenate(v) for k, v in Z.items()}; n = len(Z["ep"]); rng = np.random.default_rng(2026); B = [rng.integers(0, n, n) for _ in range(2000)]
        ci = lambda f: (lambda r: (r[0], r[3], r[4]))(bc.bca(f, B, n))
        for pt in POINTS:
            for s in CT:
                q = lambda k: Z[f"{pt}|{s}|{k}"]
                m = {"unnecessary cues per hour": lambda b: q("fd")[b].sum() / Z["hours"][b].sum(), "minutes of cue outside FoG per hour": lambda b: q("nonfogon")[b].sum() * 0.5 / 60 / Z["hours"][b].sum(),
                     "FoG time under the cue, %": lambda b: 100 * q("fogon")[b].sum() / max(Z["fog"][b].sum(), 1), "timely starts above chance, % of episodes": lambda b: 100 * (q("obs") - q("null"))[b].sum() / max(Z["ep"][b].sum(), 1),
                     "timely starts above chance per hour": lambda b: (q("obs") - q("null"))[b].sum() / Z["hours"][b].sum(), "realised cue-on, %": lambda b: 100 * q("on")[b].sum() / Z["n"][b].sum()}
                for lab, f in m.items():
                    e, lo, hi = ci(f); rows.append({"group": g, "point": pt, "controller": s, "measure": lab, "est": e, "lo": lo, "hi": hi, "participants": n, "episodes": int(Z["ep"].sum()), "hours": Z["hours"].sum()})
                ex = np.array([(q("obs") - q("null"))[b].sum() for b in B]); fd = np.array([q("fd")[b].sum() for b in B]); r = q("fd").sum() / (q("obs") - q("null")).sum()
                rr = np.where(ex > 0, fd / np.where(ex > 0, ex, 1), np.inf); rows.append({"group": g, "point": pt, "controller": s, "measure": "unnecessary cues per timely start above chance", "est": r if r > 0 else np.nan, "lo": np.quantile(rr, .025), "hi": np.quantile(rr, .975), "share of resamples at or below zero": float((ex <= 0).mean())})
            for a, b0 in (("H", "A"), ("H", "D*"), ("HGB-D", "D*")):
                e, lo, hi = ci(lambda b: Z[f"{pt}|{a}|fd"][b].sum() / Z[f"{pt}|{b0}|fd"][b].sum()); rows.append({"group": g, "point": pt, "controller": f"{a} / {b0}", "measure": "ratio of unnecessary cues", "est": e, "lo": lo, "hi": hi})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "patient_units.csv"), index=False); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 900)
    R["v"] = [f"{e:.1f} [{l:.1f}, {h:.1f}]" if "ratio" not in m else f"{e:.2f} [{l:.2f}, {h:.2f}]" for e, l, h, m in zip(R.est, R.lo, R.hi, R.measure)]
    G = R[~R.measure.str.contains("ratio")].pivot_table(index=["group", "point", "measure"], columns="controller", values="v", aggfunc="first")[list(CT)]
    print(G.loc[list(GROUPS)].to_string()); print(R[R.measure.str.contains("ratio") & R.group.isin(GROUPS)][["group", "point", "controller", "v"]].to_string(index=False))


if AR[0] == "summary":
    summary()
else:
    compute(AR[0], int(AR[1]))
