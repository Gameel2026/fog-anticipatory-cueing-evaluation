import os
from devcheck_ctl import np, pd, m3, HD, H_, D_, A_, OUTC, COHORTS, cohort_meta, full_ev, load_cues, term_table, contrast, eq_terms, ep_hours, seed_avg

SHIFTS = (-2, -1, 0, 1, 2)
NAMES = (A_, H_, HD, D_)
POOL = ("twente", "tdcsfog", "daphnet", "multimodal")


def shifted_labels(meta, d):
    ev = full_ev(meta); y = meta["y2"].to_numpy().copy(); base = np.where(y == 2, 1, y); out = base.copy()
    for s, e, a, pe in zip(ev.es, ev.ee, ev.ea, ev.pe):
        s2 = min(s + d, e - 1) if d >= 0 else max(s + d, a, pe + 1 if pe >= 0 else a)
        out[s2:e] = 2
    return out


def run(c, seed):
    meta = cohort_meta(c); ev0 = full_ev(meta); T = []
    cs = float(pd.read_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    cues = {n: load_cues(c, seed, n) for n in NAMES}
    for d in SHIFTS:
        ev = m3.Ev(meta, shifted_labels(meta, d), np.arange(len(meta)))
        assert len(ev.es) == len(ev0.es)
        t = pd.concat([term_table(ev, cues[n], n) for n in NAMES], ignore_index=True)
        T.append(t.assign(shift=d * 0.5, c_star=cs, moved=float((ev.es != ev0.es).mean())))
    pd.concat(T, ignore_index=True).to_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_onset.csv"), index=False)


def table(seeds_of):
    T = {c: [pd.read_csv(os.path.join(OUTC, c, f"seed{s}", "terms_onset.csv")) for s in ss] for c, ss in seeds_of.items()}
    rows, lev = [], []
    scopes = {"pooled": [c for c in POOL if c in T]}; scopes.update({c: [c] for c in T})
    for d in SHIFTS:
        Z = {c: seed_avg([t[t["shift"] == d * 0.5].reset_index(drop=True) for t in ts]) for c, ts in T.items()}
        for s, cs in scopes.items():
            for n in NAMES:
                e = [eq_terms(Z[c], n) for c in cs]; ep = sum(ep_hours(Z[c])[0].sum() for c in cs); h = sum(ep_hours(Z[c])[1].sum() for c in cs)
                lev.append({"scope": s, "shift_s": d * 0.5, "controller": n, "timely_%": 100 * sum(z["timely_lead1"].sum() for z in e) / ep, "fd_per_h": sum(z["fd"].sum() for z in e) / h})
            for how, pairs in (("equal cue-on", (("H - D*", H_, D_), ("A - D*", A_, D_), ("HGB-D - D*", HD, D_), ("H - HGB-D", H_, HD), ("H - A", H_, A_), ("A - HGB-D", A_, HD))),
                               (("three-way", (D_, HD, H_)), (("learner", HD, D_), ("target", H_, HD), ("total", H_, D_)))):
                for nm, x, o in pairs:
                    r = contrast([Z[c] for c in cs], x, o, how)
                    rows.append({"scope": s, "shift_s": d * 0.5, "comparison": "equal cue-on" if how == "equal cue-on" else "matched FD", "contrast": nm,
                                 **({k: r[k] for k in ("timely", "lo", "hi", "p", "fd")} if r else {"note": "no common FD support"})})
    return pd.DataFrame(lev), pd.DataFrame(rows)


if __name__ == "__main__":
    for c in COHORTS:
        run(c, 42)
    L, R = table({c: [42] for c in COHORTS})
    L.to_csv(os.path.join(OUTC, "onset_shift_levels_seed42.csv"), index=False); R.to_csv(os.path.join(OUTC, "onset_shift_contrasts_seed42.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 900)
    print(L.assign(controller=L.controller.str[:12]).pivot_table(index=["scope", "controller"], columns="shift_s", values="timely_%").round(1).to_string())
    R["v"] = [f"{a:+.2f} [{b:+.2f}, {c:+.2f}] p{p:.3f}" if a == a else "-" for a, b, c, p in zip(R.timely, R.lo, R.hi, R.p)]
    print(R.pivot(index=["scope", "comparison", "contrast"], columns="shift_s", values="v").to_string())
    print(pd.concat([pd.read_csv(os.path.join(OUTC, c, "seed42", "terms_onset.csv"), usecols=["shift", "moved"]).drop_duplicates().assign(cohort=c) for c in COHORTS]).pivot(index="cohort", columns="shift", values="moved").round(3).to_string())
