import os, json, time, pickle
import numpy as np, pandas as pd
import devcheck_polcheck as pc
from devcheck_ctl import ARGS, m3, mx5, mb, HD, H_, D_, A_, OUTC, cohort_meta, full_ev, load_cues, save_cues, cue_path, FKEYS, Parallel, delayed
from devcheck_policy import Sim, value, fit_theta, nscore, decode
import mx4_reeval as m4

SEED, NSUR = 42, 100
REF = ("tdcsfog", "defog", "fogstar", "multimodal", "daphnet")
CTL = {D_: "D*", HD: "HGB-D", A_: "A", H_: "H"}
CAP = lambda n: f"{n}, capped"
BK = pc.BKEYS


def fold_scores(c, seed, s):
    f = pc.fold_scores(c, seed, s)
    r = pickle.load(open(os.path.join(mx5.OUT, c, "checkpoints", f"fold_seed{seed}_{s}.pkl"), "rb"))
    assert np.array_equal(r["test_idx"], f["te"]) and len(r["oof"]) == len(f["tr"])
    f[A_] = (r["oof"], r["test_score"])
    return f


def capped(c, jobs):
    todo = [n for n in CTL if not os.path.exists(cue_path(c, SEED, CAP(n)))]
    if not todo:
        return
    meta = cohort_meta(c); y2 = meta["y2"].to_numpy(); ev = full_ev(meta); subs = np.unique(meta["subject"]); parts = mx5.cohort_parts(c)

    def one(s):
        f = fold_scores(c, SEED, s); d = pickle.load(open(parts["fold_pkl"](SEED, s), "rb"))
        tr, te, b = f["tr"], f["te"], f["b"]
        assert np.array_equal(d["tr_all"], tr) and np.array_equal(d["test_idx"], te)
        f[D_] = (d["oof"], d["test_score"]); et, ee = m3.Ev(meta, y2, tr), m3.Ev(meta, y2, te); out, info = {}, []
        for src in todo:
            a, t = f[src]; st, se = Sim(et, pc.stream(et, nscore(a, a))), Sim(ee, pc.stream(ee, nscore(a, t))); out[src] = {}
            for v, k, tg, fa in [("burden", k, b["targets"][k], None) for k in BK] + [("frontier", k, b["target"], m * b["fa_budget"]) for m, k in zip(mx5.FA_MULT, FKEYS)]:
                vals = []
                for p in pc.GRID:
                    st.last = None; vals.append(value(st, p, tg, fa))
                p = pc.GRID[int(np.argmax(vals))]; st.last = None; th, _ = fit_theta(st, p, tg); _, _, M, L, g = decode(p)
                w = p[:8]; se.run(np.ascontiguousarray(se.X @ w), np.ascontiguousarray(se.X @ w), th, th - g, M, L)
                out[src][(v, k)] = se.st >= 0; info.append({"controller": CAP(src), "subject": s, "variant": v, "key": k, "M": M, "L": L, "g": g})
        return te, out, info
    t0 = time.time(); R = Parallel(n_jobs=jobs)(delayed(one)(s) for s in subs)
    for n in todo:
        cues = {k: np.zeros(ev.n, bool) for k in R[0][1][n]}
        for te, o, _ in R:
            for k in cues:
                cues[k][te] = o[n][k]
        save_cues(c, SEED, CAP(n), cues)
    pd.DataFrame([i for r in R for i in r[2]]).to_csv(os.path.join(OUTC, c, f"seed{SEED}", "capped_choices_inflation.csv"), index=False)
    print(time.strftime("%H:%M:%S"), c, "capped cues for", [CTL[n] for n in todo], f"{time.time() - t0:.0f} s", flush=True)


def terms(c):
    meta = cohort_meta(c); ev = full_ev(meta)
    ref = json.load(open(os.path.join(m4.OUT, c, "refs_primary.json")))["primary_reference"]["timely_lead1_%"]
    refs = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    si, esi, ns = mb._index(ev); fog = ev.fog.astype(float)
    rows = []
    for n in list(CTL) + [CAP(n) for n in CTL]:
        cues = load_cues(c, SEED, n); rng = np.random.default_rng(SEED + 9100)
        for (v, k), cue in cues.items():
            lc = mb.light_counts(ev, cue)
            nm, nr = np.zeros(ns), np.zeros(ns)
            for _ in range(NSUR):
                x = refs.surrogate_values(ref, cue, rng)
                bk = x[refs.n_ep:].reshape(refs.back_idx.shape) & refs.back_ok
                nm += np.bincount(esi, weights=m3.timely_flags(ev, bk).astype(float), minlength=ns)
                nr += np.bincount(esi, weights=m3.timely_flags(ev, bk, merged=False).astype(float), minlength=ns)
            rows.append(pd.DataFrame({"controller": n, "variant": v, "key": k, "subject": ev.subjects, "episodes": lc["episodes"], "hours": lc["windows"] * 0.5 / 3600,
                                      "windows": lc["windows"], "on_windows": lc["on_windows"], "fd": lc["fd"], "timely_lead1": lc["timely_lead1"], "timely_raw": lc["timely_raw"],
                                      "null_lead1": nm / NSUR, "null_raw": nr / NSUR, "fog_windows": np.bincount(si, weights=fog, minlength=ns),
                                      "fog_on": np.bincount(si, weights=fog * cue, minlength=ns), "reference": ref}))
        print(time.strftime("%H:%M:%S"), c, n, "terms done", flush=True)
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(os.path.join(OUTC, c, f"seed{SEED}", "terms_inflation.csv"), index=False)


Q = ("timely_lead1", "timely_raw", "null_lead1", "null_raw", "fog_on", "fog_windows", "fd", "on_windows")


def curve(T, n):
    g = T[(T.controller == n) & (T.variant == "frontier")]; keys = list(dict.fromkeys(g["key"]))
    h = g[g.key == keys[0]]["hours"].sum()
    return [g[g.key == k]["fd"].sum() / h for k in keys], {q: [g[g.key == k][q].to_numpy() for k in keys] for q in Q}


def matched(T, n, lo, hi):
    xs, M = curve(T, n); grid = np.linspace(lo, hi, 21)
    return {q: np.mean([mx5.interp_counts(xs, M[q], x) for x in grid], axis=0) for q in Q}


def own(T, n):
    g = T[(T.controller == n) & (T.variant == "burden") & (T.key == "primary")]
    return {q: g[q].to_numpy() for q in Q}


def summarise():
    per = {}
    for c in REF:
        T = pd.read_csv(os.path.join(OUTC, c, f"seed{SEED}", "terms_inflation.csv"))
        names = list(CTL) + [CAP(n) for n in CTL]; xs = {n: curve(T, n)[0] for n in names}
        lo, hi = max(min(v) for v in xs.values()), min(max(v) for v in xs.values())
        g0 = T[(T.controller == D_) & (T.variant == "burden") & (T.key == "primary")]
        per[c] = {"ep": g0["episodes"].to_numpy(), "hrs": g0["hours"].to_numpy(), "lo": lo, "hi": hi, "own": {n: own(T, n) for n in names}, "fd": {n: matched(T, n, lo, hi) for n in names} if hi > lo else None}
        print(c, f"common support over 8 curves: {lo:.1f}-{hi:.1f} FD/h", flush=True)
    use = [c for c in REF if per[c]["fd"] is not None]
    E = np.concatenate([per[c]["ep"] for c in use]); hrs = np.concatenate([per[c]["hrs"] for c in use])
    stages = [("Conventional: restart rule allowed, raw timely, own operating point, no chance reference", "own", True, "timely_raw", None),
              ("No restart rule", "own", False, "timely_raw", None),
              ("Merged timely rule", "own", False, "timely_lead1", None),
              ("Matched FD", "fd", False, "timely_lead1", None),
              ("Validated chance reference subtracted (ours)", "fd", False, "timely_lead1", "null_lead1")]
    alone = [("Ours", "fd", False, "timely_lead1", "null_lead1"), ("Ours + restart rule", "fd", True, "timely_lead1", "null_lead1"),
             ("Ours + raw timely", "fd", False, "timely_raw", "null_raw"), ("Ours + own operating point", "own", False, "timely_lead1", "null_lead1"),
             ("Ours, no chance reference", "fd", False, "timely_lead1", None)]
    rng = np.random.default_rng(11); B = [rng.integers(0, len(E), len(E)) for _ in range(1000)]
    out = []
    for block, spec in (("cumulative", stages), ("one at a time", alone)):
        for lab, where, cap, q, nq in spec:
            for n, s in CTL.items():
                k = CAP(n) if cap else n
                get = lambda qq: np.concatenate([per[c][where][k][qq] for c in use])
                num = get(q) - (get(nq) if nq else 0); fo, fw, fd = get("fog_on"), get("fog_windows"), get("fd")
                bs = [100 * num[b].sum() / E[b].sum() for b in B]
                out.append({"block": block, "stage": lab, "controller": s, "apparent anticipation (% of episodes)": 100 * num.sum() / E.sum(),
                            "lo": np.quantile(bs, .025), "hi": np.quantile(bs, .975), "FoG time under cue (%)": 100 * fo.sum() / fw.sum(),
                            "FD/h": fd.sum() / hrs.sum()})
            for x, o in ((H_, D_), (A_, D_)):
                kx, ko = (CAP(x), CAP(o)) if cap else (x, o)
                g = lambda k, qq: np.concatenate([per[c][where][k][qq] for c in use])
                d = (g(kx, q) - (g(kx, nq) if nq else 0)) - (g(ko, q) - (g(ko, nq) if nq else 0))
                bs = [100 * d[b].sum() / E[b].sum() for b in B]
                out.append({"block": block, "stage": lab, "controller": f"{CTL[x]} - {CTL[o]}", "apparent anticipation (% of episodes)": 100 * d.sum() / E.sum(),
                            "lo": np.quantile(bs, .025), "hi": np.quantile(bs, .975)})
    R = pd.DataFrame(out); R.to_csv(os.path.join(OUTC, "inflation_seed42.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); print("cohorts:", use); print(R.round(1).to_string(index=False))


if __name__ == "__main__":
    a = ARGS[0]
    cs = ARGS[1].split(",") if len(ARGS) > 1 else REF
    if a == "capped":
        for c in cs:
            capped(c, int(os.environ.get("JOBS", "3")))
    elif a == "terms":
        for c in cs:
            terms(c)
    elif a == "summary":
        summarise()
