import os
from devcheck_ctl import ARGS, np, pd, m3, mx5, mb, HD, H_, D_, A_, OUTC, cohort_meta, full_ev, load_cues, seed_avg, support
import devcheck_guard as G
from devcheck_hybrid2 import SEL, FUS, SUS, HOLD
from devcheck_episodes import TYPES, flags, weights
from devcheck_onset import SHIFTS, shifted_labels

NEW = (SEL, FUS, SUS, HOLD)


def load(c, s):
    d = os.path.join(OUTC, c, f"seed{s}"); T = pd.concat([pd.read_csv(os.path.join(d, f"terms_{k}.csv")) for k in ("base", "hybrid2")], ignore_index=True)
    T["c_star"] = float(T["c_star"].iloc[0]); return G.add_fog(T, c, s, load_cues)


def agg(c, seeds):
    Z = [load(c, s) for s in seeds]; a = seed_avg(Z); a["fog_on"] = np.mean([z["fog_on"].to_numpy() for z in Z], axis=0); return a


def verdict(R):
    g = lambda o: R[(R.scope == "pooled") & (R.how == "matched FD") & (R.x == SEL) & (R.o == o)]
    h, d, k = g(H_).iloc[0], g(HD).iloc[0], g(HOLD); v = {"1 timely vs H, lower bound > -1.5": h.timely_lo > -1.5, "2 FoG time vs H, lower bound > 0": h.fogtime_lo > 0, "3 cue-on vs H, estimate <= 0": h.cue_on <= 0, "4 timely vs HGB-D, lower bound > 0": d.timely_lo > 0}
    if len(k):
        k = k.iloc[0]; v["5 beats H with off-delay"] = (k.timely_lo > 0 or k.fogtime_lo > 0) and not (k.timely_hi < 0 or k.fogtime_hi < 0)
    for a, b in v.items():
        print(a, "->", bool(b))
    print("condition 5:", "evaluated" if len(g(HOLD)) else "no common FD support", "| CRITERION 29.2:", "PASS" if all(v.values()) and len(g(HOLD)) else "FAIL")


def tables(seeds, tag, cs):
    T = {c: agg(c, seeds) for c in cs}; rows, lev = [], []; scopes = ([("pooled", G.POOL)] if set(G.POOL) <= set(cs) else []) + [(c, (c,)) for c in cs]; four = (SEL, H_, HD, D_)
    for c, t in T.items():
        e, h = G.ep_hours(t); fw = G.fogw(t)
        for how in ("matched FD", "equal cue-on"):
            for n in (*NEW, H_, HD, D_, A_):
                a = G.levels(t, n, how, four if n in four else (*four, n))
                if a is not None:
                    lev.append({"cohort": c, "how": how, "controller": n, "timely": 100 * a["timely_lead1"].sum() / e.sum(), "fog_time": 100 * a["fog_on"].sum() / fw.sum(), "fd": a["fd"].sum() / h.sum(), "cue_on": 100 * a["on_windows"].sum() / (7200 * h.sum())})
    for sc, q in scopes:
        for how, nm in (("matched FD", None), ("matched FD, four-controller support", four), ("equal cue-on", None)):
            for x, o in [(SEL, H_), (SEL, HD), (SEL, HOLD), (SEL, D_), (SEL, A_), (SUS, H_), (SUS, HD), (FUS, H_), (FUS, HD), (SUS, FUS), (HOLD, H_), (H_, D_), (H_, HD)]:
                if nm and not {x, o} <= set(four):
                    continue
                r = G.contrast([T[c] for c in q], x, o, "equal cue-on" if how == "equal cue-on" else "matched FD", nm)
                if r is not None:
                    rows.append({"scope": sc, "how": how, "x": x, "o": o, **r})
    R, L = pd.DataFrame(rows), pd.DataFrame(lev); R.to_csv(os.path.join(OUTC, f"hybrid2_contrasts_{tag}.csv"), index=False); L.to_csv(os.path.join(OUTC, f"hybrid2_levels_{tag}.csv"), index=False)
    print(L.round(1).to_string(index=False)); print(pd.DataFrame({"scope": R.scope, "how": R.how, "contrast": [f"{a[:16]} - {b[:16]}" for a, b in zip(R.x, R.o)], **{k: [G.fmt(r, k) for _, r in R.iterrows()] for k in ("timely", "fogtime", "cue_on", "fd")}, "flag": R.flag}).to_string(index=False))
    ch = pd.concat([pd.read_csv(os.path.join(OUTC, c, f"seed{s}", "hybrid2_choices.csv")).assign(cohort=c) for c in cs for s in seeds]); ch = ch[(ch.controller == SEL) & (ch.variant == "frontier")]
    print((100 * ch.groupby("cohort")["rule"].value_counts(normalize=True).unstack(fill_value=0)).round(0).to_string())
    if "pooled" in set(R.scope):
        verdict(R)
    return T


def types(seeds, c="tdcsfog"):
    meta = cohort_meta(c); ev0 = full_ev(meta); ft = ev0.ftype[ev0.es]; names = (SEL, SUS, FUS, H_, HD, D_); rows = []; T = {s: load(c, s) for s in seeds}; Q = {(s, n): load_cues(c, s, n) for s in seeds for n in names}
    hrs = ev0.n * 0.5 / 3600; mixes = {}
    for s in seeds:
        xs, lo, hi = support(T[s], (SEL, H_, HD, D_)); grid = np.linspace(lo, hi, 21)
        for n in names:
            q = Q[(s, n)]; b = [k for k in q if k[0] == "burden"]; i, j, w = weights([q[k].mean() for k in b], float(T[s].c_star.iloc[0])); mixes[("equal cue-on", s, n)] = {b[i]: 1 - w, b[j]: w}
            fr = [k for k in q if k[0] == "frontier"]; fd = [mb.false_deliveries(ev0, q[k]).sum() / hrs for k in fr]; m = {}
            for x in grid:
                i, j, w = weights(fd, x); m[fr[i]] = m.get(fr[i], 0) + (1 - w) / 21; m[fr[j]] = m.get(fr[j], 0) + w / 21
            mixes[("matched FD", s, n)] = m
    for d in SHIFTS:
        ev = m3.Ev(meta, shifted_labels(meta, d), np.arange(len(meta))); L = (ev.ee - ev.es).astype(float); F = {(s, n, k): flags(ev, Q[(s, n)][k]) for (h, s, n), m in mixes.items() for k in m}
        for how in ("matched FD", "equal cue-on"):
            t = {n: np.mean([sum(w * F[(s, n, k)][1].astype(float) for k, w in mixes[(how, s, n)].items()) for s in seeds], axis=0) for n in names}; on = {n: np.mean([sum(w * F[(s, n, k)][3].astype(float) for k, w in mixes[(how, s, n)].items()) for s in seeds], axis=0) for n in names}
            for k, nm in enumerate(TYPES[c]):
                m = ft == k; _, g = np.unique(ev.esubj[m], return_inverse=True); e = np.bincount(g).astype(float); fw = np.bincount(g, L[m])
                for x, o in ((SEL, H_), (SEL, HD), (SEL, D_), (SUS, HD), (FUS, HD), (H_, HD), (H_, D_)):
                    z, v = np.bincount(g, (t[x] - t[o])[m]), np.bincount(g, (on[x] - on[o])[m]); r, r2 = mb.invert(z, e / 100, mc=mx5.N_INV), mb.invert(v, fw / 100, mc=mx5.N_INV); lp = 100 * (z.sum() - z) / (e.sum() - e); lf = 100 * (v.sum() - v) / (fw.sum() - fw)
                    rows.append({"how": how, "type": nm, "n": int(m.sum()), "patients": len(e), "shift": d / 2, "x": x, "o": o, "timely_x": 100 * t[x][m].mean(), "timely_o": 100 * t[o][m].mean(), "timely": r[0], "timely_lo": r[3], "timely_hi": r[4], "timely_p": r[2], "lopo_min": lp.min(), "lopo_max": lp.max(),
                                 "fogtime_x": 100 * on[x][m].sum() / L[m].sum(), "fogtime_o": 100 * on[o][m].sum() / L[m].sum(), "fogtime": r2[0], "fogtime_lo": r2[3], "fogtime_hi": r2[4], "fogtime_p": r2[2], "fog_lopo_min": lf.min(), "fog_lopo_max": lf.max()})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTC, f"hybrid2_types_{c}.csv"), index=False); Z = R[R.type == "start hesitation"].copy(); Z["contrast"] = [f"{a[:14]} - {b[:14]}" for a, b in zip(Z.x, Z.o)]
    Z["v"] = [f"{G.fmt(r, 'timely')} ({r.lopo_min:+.1f}..{r.lopo_max:+.1f})" for _, r in Z.iterrows()]; print(Z.pivot(index=["how", "contrast"], columns="shift", values="v").to_string())
    Y = R[R["shift"] == 0]; print(pd.DataFrame({"how": Y.how, "type": Y.type, "contrast": [f"{a[:14]} - {b[:14]}" for a, b in zip(Y.x, Y.o)], "levels": [f"{a:.1f}/{b:.1f}" for a, b in zip(Y.timely_x, Y.timely_o)], "timely": [G.fmt(r, "timely") for _, r in Y.iterrows()], "fog levels": [f"{a:.1f}/{b:.1f}" for a, b in zip(Y.fogtime_x, Y.fogtime_o)], "fogtime": [G.fmt(r, "fogtime") for _, r in Y.iterrows()]}).to_string(index=False))


if __name__ == "__main__":
    S = tuple(int(x) for x in ARGS[1].split(","))
    if ARGS[0] == "types":
        types(S)
    else:
        tables(S, ARGS[0], tuple(ARGS[2].split(",")) if len(ARGS) > 2 else G.CS)
