import os
from devcheck_ctl import ROOT, np, pd, m3, m4, HD, A_, H_, D_, OUTC, cohort_meta, full_ev, fold_scores, load_cues, term_table, eq_terms
from devcheck_episodes import primary_cue
from sklearn.metrics import roc_auc_score

OUTL = os.path.join(ROOT, "results_devcheck", "labels"); os.makedirs(OUTL, exist_ok=True)
R = os.path.join(m4.KAGGLE, "Competition Dataset")
EV = pd.read_csv(os.path.join(R, "events.csv"))
MP = pd.read_csv(os.path.join(m4.KAGGLE, "daphnet_format", "kaggle_subject_mapping.csv"))


def marks(e, n, k):
    m = np.zeros(n, bool)
    for a, b in zip(e.Init, e.Completion):
        m[int(round(a * k)):int(round(b * k))] = True
    return m


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def check():
    rows = []
    for r in MP.itertuples(index=False):
        p = os.path.join(R, "train", r.kind, r.Id + ".csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p); fs = 128 if r.kind == "tdcsfog" else 100; e = EV[EV.Id == r.Id]
        f = d["Event"].to_numpy() > 0 if r.kind == "notype" else d[["StartHesitation", "Turn", "Walking"]].to_numpy().sum(1) > 0
        if not len(e) and not f.any():
            continue
        rows.append({"kind": r.kind, "Id": r.Id, "events": len(e), "file_s": f.sum() / fs, "events_s": float((e.Completion - e.Init).sum()), "iou, seconds x fs": iou(f, marks(e, len(d), fs)), "iou, seconds used as row numbers": iou(f, marks(e, len(d), 1))})
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUTL, "released_labels_vs_events_table.csv"), index=False)
    print(D.groupby("kind").agg(files=("Id", "size"), events=("events", "sum"), file_s=("file_s", "sum"), events_s=("events_s", "sum"), median_iou_fs=("iou, seconds x fs", "median"), p5_iou_fs=("iou, seconds x fs", lambda v: v.quantile(.05)), median_iou_rows=("iou, seconds used as row numbers", "median"), min_iou_rows=("iou, seconds used as row numbers", "min")).round(3).to_string())
    print(D[(D.kind != "notype") & (D["iou, seconds x fs"] < .9)].round(3).to_string())


def corrected(meta):
    k = {(int(r.S[1:3]), int(r.S[4:6])): r for r in MP[MP.folder == "defog_back"].itertuples(index=False)}
    y = meta["y2"].to_numpy().copy(); kind = np.empty(len(meta), object); g = meta.groupby(["subject", "seg"], sort=False).indices
    for (s, run), idx in meta.groupby(["subject", "run"], sort=False).indices.items():
        r = k[(s, run)]; kind[idx] = r.kind
        if r.kind != "notype":
            continue
        d = pd.read_csv(os.path.join(R, "train", r.kind, r.Id + ".csv"), usecols=["Valid", "Task"]); f = marks(EV[EV.Id == r.Id], len(d), 100)
        lab = np.where(f, 2, 1); lab[~(d["Valid"].astype(bool) & d["Task"].astype(bool)).to_numpy()] = 0; lab = m4.merge_gaps(lab, 100); j = 0
        for sg, (a, b) in enumerate(m4.runs_of(lab != 0)):
            if b - a < 150:
                continue
            n = (b - a) // 50; ii = g[(s, run * 100000 + sg)]; assert len(ii) == n
            y[ii] = np.where((lab[a:a + n * 50].reshape(n, 50) == 2).sum(1) >= 30, 2, 1); j += n
        assert j == len(idx)
    return y, kind


if __name__ == "__main__":
    check()
    meta = cohort_meta("defog"); y0 = meta["y2"].to_numpy(); y, kind = corrected(meta); nt = kind == "notype"
    e0, e1 = full_ev(meta), m3.Ev(meta, y, np.arange(len(meta)))
    for nm, e, yy in (("as used", e0, y0), ("corrected", e1, y)):
        q = nt[e.es]; print(nm, "| episodes typed/notype", int((~q).sum()), int(q.sum()), "| FoG windows % typed/notype", round(100 * (yy[~nt] == 2).mean(), 1), round(100 * (yy[nt] == 2).mean(), 1), "| patients with FoG", len(np.unique(e.esubj)), "| <2 s %", round(100 * ((e.ee - e.es) < 4).mean(), 1))
    print("windows in notype %", round(100 * nt.mean(), 1), "| true FoG windows trained and scored as non-FoG", int(((y == 2) & (y0 != 2)).sum()), "of", int((y == 2).sum()), "| false FoG windows", int(((y != 2) & (y0 == 2)).sum()))
    h = np.zeros(len(meta)); g = np.zeros(len(meta))
    for s in e0.subjects:
        f = fold_scores("defog", 42, s); h[f["te"]] = f[H_][1]; g[f["te"]] = f[HD][1]
    for nm, sc in (("D", primary_cue("defog")[1]), ("HGB-D", g), ("H", h)):
        print(nm, "held-out AUC FoG vs not | typed", round(roc_auc_score(y0[~nt] == 2, sc[~nt]), 3), "| notype, labels as used", round(roc_auc_score(y0[nt] == 2, sc[nt]), 3), "| notype, corrected", round(roc_auc_score(y[nt] == 2, sc[nt]), 3))
    cs = float(pd.read_csv(os.path.join(OUTC, "defog", "seed42", "terms_base.csv"), nrows=1)["c_star"].iloc[0]); rows = []
    for nm, e in (("labels as used", e0), ("corrected labels, no refit", e1)):
        q = m3.pooled(e.counts(primary_cue("defog")[0])); rows.append({"labels": nm, "controller": "D primary", "episodes": q["episodes"], "coverage": q["coverage_%"], "timely": q["timely_lead1_%"], "cue_on": q["cue_on_%"], "fd": q["false_deliveries_per_h"]})
        for n in (D_, HD, H_, A_):
            T = term_table(e, load_cues("defog", 42, n), n); T["c_star"] = cs; z = eq_terms(T, n); ep = len(e.es)
            rows.append({"labels": nm, "controller": n, "episodes": ep, "coverage": 100 * z["detected"].sum() / ep, "timely": 100 * z["timely_lead1"].sum() / ep, "cue_on": 100 * cs, "fd": z["fd"].sum() / (e.n / 7200)})
    print(pd.DataFrame(rows).round(1).to_string(index=False)); pd.DataFrame(rows).to_csv(os.path.join(OUTL, "defog_corrected_labels_no_refit_seed42.csv"), index=False)
