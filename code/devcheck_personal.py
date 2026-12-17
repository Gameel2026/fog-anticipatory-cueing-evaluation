import os, sys, glob
import numpy as np
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "devcheck_target.py")).read()
exec(_src[:_src.index("def fold_match(")])
from sklearn.metrics import roc_auc_score
part = np.full(n, -1)
if cohort == "twente":
    for subj_i, f in enumerate(sorted(glob.glob(os.path.join(m3.TWENTE, "PD*_AllActivities_FOG.npz"))), start=1):
        z = np.load(f, allow_pickle=True); X_ = z["xTensor"]; md = z["Metadata"]
        starts = [0] + [i + 1 for i in range(len(X_) - 1) if next((k for k in m3.OFFSETS if np.array_equal(X_[i, k:], X_[i + 1, :120 - k])), None) is None]
        sess = [0 if "[Morning]" in md[s] else 1 if "[Afternoon]" in md[s] else -1 for s in starts]
        m_ = subj == subj_i
        segs = meta.seg.to_numpy()[m_]
        part[np.flatnonzero(m_)] = np.array(sess)[segs]
else:
    mp = pd.read_csv(os.path.join(m4.KAGGLE, "daphnet_format", "kaggle_subject_mapping.csv"))
    mp = mp[mp.folder == "tdcsfog_back"]
    vis = {(int(s[1:3]), int(s[4:6])): v for s, v in zip(mp.S, mp.Visit)}
    v_ = np.array([vis.get((a, b), -1) for a, b in zip(subj, meta.run.to_numpy())])
    part = np.full(n, -1)
    for p in range(NP):
        m_ = (P == p) & (v_ > 0)
        if m_.any():
            v0 = v_[m_].min()
            part[m_] = np.where(v_[m_] == v0, 0, 1)
log(f"windows without a calibration/evaluation part: {int((part < 0).sum())} of {n}")
ep_p, ep_part = P[ev.es], part[ev.es]
inc, rows_inc = [], []
for p in range(NP):
    c0, c1 = int(((ep_p == p) & (ep_part == 0)).sum()), int(((ep_p == p) & (ep_part == 1)).sum())
    nunit = int(np.unique(part[(P == p) & (part >= 0)]).size) if cohort == "twente" else int(np.unique(v_[(P == p) & (v_ > 0)]).size)
    ok = c0 >= 5 and c1 >= 5 and nunit >= 2
    reason = "" if ok else ("single visit/session" if nunit < 2 else "fewer than 5 episodes in a part")
    rec = {"patient": p, "subject": subj[P == p][0], "units": nunit, "episodes calibration": c0, "episodes evaluation": c1, "included": ok, "reason": reason}
    if cohort != "twente":
        vv = np.unique(v_[(P == p) & (v_ > 0)])
        rec["calibration visit"] = int(vv.min()) if vv.size else -1
        rec["evaluation visits"] = " ".join(map(str, vv[1:]))
    rows_inc.append(rec)
    if ok:
        inc.append(p)
tab = pd.DataFrame(rows_inc); tab.to_csv(os.path.join(OUTD, f"{cohort}__personal_inclusion.csv"), index=False)
log(f"included {len(inc)} of {NP}; excluded subjects: {tab.loc[~tab.included, 'subject'].tolist()}")
if not inc:
    log("STOP: no patient meets the inclusion rule (>= 2 visits/sessions and >= 5 episodes in calibration and evaluation); see the inclusion csv")
    sys.exit(0)
evalm = np.isin(P, inc) & (part == 1)
rng0 = np.random.default_rng(17)
lp = pd.Series(np.flatnonzero(negok & evalm)).groupby(lkey[negok & evalm]).apply(np.array).to_dict()
PP = {}
for lab, leads in (("1-4 s", list(range(2, 9))), ("0.5 s", [1])):
    pp, nn = [], []
    for s in ev.es[evalm[ev.es]]:
        cand = [s - l for l in leads if s - l >= ev.seg_start[s] + H - 1 and y4[s - l] == 1 and evalm[s - l]]
        if not cand:
            continue
        w = cand[rng0.integers(0, len(cand))]; c = lp.get(lkey[w])
        if c is None:
            continue
        pp.append(w); nn.append(c[rng0.integers(0, len(c))])
    PP[lab] = (np.array(pp, int), np.array(nn, int))
log("evaluation pairs", {k: len(v[0]) for k, v in PP.items()})


def rows_of(mask, rng):
    pos = np.flatnonzero(posok & mask); neg = np.flatnonzero(negok & mask)
    if cohort == "twente" and len(neg) > m3.NOFOG_RATIO * len(pos):
        neg = np.sort(rng.choice(neg, m3.NOFOG_RATIO * len(pos), replace=False))
    r = np.r_[pos, neg]; y_ = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    return r, y_, np.where(y_ == 1, len(y_) / (2 * max(len(pos), 1)), len(y_) / (2 * max(len(neg), 1)))


def rf_fit(X, r, y_, w, pred):
    feats = m4.mi_rank(X[r], y_, SEED)[:m4.K_FEATS]
    rf = RandomForestClassifier(n_estimators=m4.N_TREES, n_jobs=-1, random_state=SEED).fit(X[r][:, feats], y_, sample_weight=w)
    return rf.predict_proba(X[pred][:, feats])[:, 1]


X = F4
sc = {"A": np.full(n, np.nan), "personal": np.full(n, np.nan)}
for p in inc:
    rng = np.random.default_rng(SEED + p)
    ro, yo, wo = rows_of((P != p), rng)
    rc, yc, wc = rows_of((P == p) & (part == 0), rng)
    pred = np.flatnonzero((P == p) & (part == 1) & elig)
    sc["A"][pred] = rf_fit(X, ro, yo, wo, pred)
    wc = wc * (wo.sum() / wc.sum())
    sc["personal"][pred] = rf_fit(X, np.r_[ro, rc], np.r_[yo, yc], np.r_[wo, wc], pred)
    log(f"patient {p} done ({len(rc)} calibration rows, {len(pred)} evaluation windows)")
t2 = np.array([ev.zone[elig & ~np.isin(P, [p])].mean() for p in inc]).mean()
zA = np.load(os.path.join(OUTD, f"{cohort}__RF_as_A__A_target__k1__A_features.npz"))
for k in sc:
    s_ = sc[k]
    np.savez(os.path.join(OUTD, f"{cohort}__personal__{k}.npz"), **{f"pos_{k2}": s_[v[0]] for k2, v in PP.items()},
             **{f"neg_{k2}": s_[v[1]] for k2, v in PP.items()}, **{f"pat_{k2}": P[v[0]] for k2, v in PP.items()},
             sc=s_.astype(np.float32), P=P.astype(np.int16), zone_ok=zone_ok & evalm, elig=elig & evalm, un=zA["un"],
             t2=np.array([t2]), fp_all=np.zeros((NP, 2)), fp_un=np.zeros((NP, 2)))
    pp, nn = PP["1-4 s"]
    if len(pp) == 0:
        log(k, "no 1-4 s evaluation pairs")
        continue
    log(k, "AUC 1-4 s", round(roc_auc_score(np.r_[np.ones(len(pp)), np.zeros(len(nn))], np.r_[s_[pp], s_[nn]]), 3))
