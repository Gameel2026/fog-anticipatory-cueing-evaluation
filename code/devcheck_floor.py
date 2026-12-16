import os, pickle
from devcheck_ctl import ARGS, np, pd, m3, m4, OUTC, cohort_meta, full_ev

pd.set_option("display.width", 250)
rows, fold = [], []
for c in (ARGS[0].split(",") if ARGS else ("multimodal", "fogstar", "daphnet", "tdcsfog", "defog", "twente")):
    meta = cohort_meta(c); ev = full_ev(meta); y2 = meta["y2"].to_numpy(); yu = (m3.relabel(meta, y2) != 0).astype(int)
    p = os.path.join(m3.CK, "run_AG4_pre8_seed42.pkl") if c == "twente" else os.path.join(m4.OUT, c, "checkpoints", "run_F4_pre8_seed42.pkl")
    r = pickle.load(open(p, "rb"))
    for fl in (0.0, 0.60, 0.70, 0.80):
        cue = np.zeros(ev.n, bool); diff = 0
        for s, (oof, tr) in r["oof"].items():
            et = m3.Ev(meta, y2, tr)
            th = m3.select_rule(et, oof, yu[tr], m3.GRID, spec_min=fl)
            sens, spec, f1 = m3.window_rates(yu[tr], et.hyst(oof, *th))
            te = np.flatnonzero(meta["subject"].to_numpy() == s)
            cue[te] = m3.Ev(meta, y2, te).hyst(r["score"][te], *th)
            fold.append({"cohort": c, "patient": s, "floor": fl, "theta_on": th[0], "theta_off": th[1], "oof_sens": sens, "oof_spec": spec, "oof_f1": f1})
        q = m3.pooled(ev.counts(cue))
        rows.append({"cohort": c, "floor": fl, "equals primary cue": bool(np.array_equal(cue, r["cues"]["controller"])), "coverage_%": q["coverage_%"], "cue_on_%": q["cue_on_%"], "fd_per_h": q["false_deliveries_per_h"]})
F = pd.DataFrame(fold)
g = F.set_index(["cohort", "patient", "floor"])[["theta_on", "theta_off"]].apply(tuple, axis=1).unstack()
R = pd.DataFrame(rows)
for fl in (0.60, 0.80):
    R.loc[R.floor == fl, "folds with a different point than 0.70"] = [int((g.loc[c][fl] != g.loc[c][0.70]).sum()) for c in R[R.floor == fl].cohort]
R["median oof spec"] = [F[(F.cohort == r.cohort) & (F.floor == r.floor)].oof_spec.median() for r in R.itertuples()]
R["patients"] = [F[F.cohort == c].patient.nunique() for c in R.cohort]
print(R.round(2).to_string(index=False))
print(F[F.cohort == "multimodal"].pivot(index="patient", columns="floor", values=["theta_on", "theta_off", "oof_spec", "oof_f1"]).round(3).to_string())
R.to_csv(os.path.join(OUTC, "specificity_floor_check_seed42.csv"), index=False); F.to_csv(os.path.join(OUTC, "specificity_floor_folds_seed42.csv"), index=False)
