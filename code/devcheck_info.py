import os, sys, pickle, time, glob
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
from scipy.stats import norm
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import mx3_twente as m3, mx4_reeval as m4
from fast_features import fast_extract
from fog_pipeline import Config, bandpass
try:
    import psutil; psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass
OUTD = os.path.join(ROOT, "results_devcheck"); os.makedirs(OUTD, exist_ok=True)
cohort = sys.argv[1]; SEED = 42; H = 16
DAPHNET_RAW = os.environ.get("FOG_DAPHNET_RAW", os.path.join("daphnet", "dataset"))
t0 = time.time()
log = lambda *a: print(f"[{cohort} {time.time() - t0:6.0f}s]", *a, flush=True)
ORIG_OUT = m4.OUT
if cohort == "twente":
    meta, sig, _, _ = m3.build_cohort()
    F4 = np.load(os.path.join(m3.CK, "features_AG4.npy"), mmap_mode="r")
    fs = m3.FS
else:
    cp = [os.path.join(ORIG_OUT, cohort, "checkpoints", "cohort.pkl")] + [os.path.join(ROOT, d, "results_mx4", cohort, "checkpoints", "cohort.pkl") for d in ("to_laptopA_2", "to_laptopA")]
    meta, sig, _ = pickle.load(open([p for p in cp if os.path.exists(p)][0], "rb"))
    if not os.path.exists(os.path.join(ORIG_OUT, cohort, "checkpoints", "features_F4.npy")):
        m4.OUT = os.path.join(OUTD, "mx4_cache"); os.makedirs(os.path.join(m4.OUT, cohort, "checkpoints"), exist_ok=True)
    F4 = m4.features(cohort, meta, sig, "F4")
    fs = m4.COHORTS[cohort]["fs"]
meta = meta.reset_index(drop=True); n = len(meta); Wn = fs // 2
F4 = np.asarray(F4, np.float32)
y2 = meta["y2"].to_numpy(); y4 = m3.relabel(meta, y2)
ev = m3.Ev(meta, y2, np.arange(n))
subj = meta.subject.to_numpy(); P = pd.factorize(subj)[0]; NP = P.max() + 1
seg_pos = np.arange(n) - ev.seg_start
elig = seg_pos >= H - 1
tb = np.digitize(seg_pos, [30, 60, 120, 240])
el = meta["element"].astype(str).to_numpy() if "element" in meta else np.full(n, "-")
lkey = pd.Series(list(zip(P, meta["act_ref"].to_numpy(), el, tb))).factorize()[0]
negok = (y4 == 0) & elig
rng0 = np.random.default_rng(7)
lpool = pd.Series(np.flatnonzero(negok)).groupby(lkey[negok]).apply(np.array).to_dict()
pp, nn, on = [], [], []
for k, s in enumerate(ev.es):
    cand = [s - l for l in range(2, 9) if s - l >= ev.seg_start[s] + H - 1 and y4[s - l] == 1]
    if not cand:
        continue
    w = cand[rng0.integers(0, len(cand))]
    c = lpool.get(lkey[w])
    if c is None:
        continue
    pp.append(w); nn.append(c[rng0.integers(0, len(c))]); on.append(k)
pp, nn, on = np.array(pp, int), np.array(nn, int), np.array(on, int)
PT = np.r_[pp, nn]; LAB = np.r_[np.ones(len(pp), bool), np.zeros(len(nn), bool)]; PAT = np.r_[P[pp], P[nn]]
assert np.array_equal(P[pp], P[nn])
log(f"label-matched 1-4 s pairs: {len(pp)} from {len(np.unique(P[pp]))} patients")


def rank_tf(Xtr):
    Xs = np.sort(Xtr, 0); m = len(Xs)

    def f(X):
        r = np.empty(X.shape)
        for j in range(X.shape[1]):
            r[:, j] = 0.5 * (np.searchsorted(Xs[:, j], X[:, j], "left") + np.searchsorted(Xs[:, j], X[:, j], "right"))
        return norm.ppf((r + 0.5) / (m + 1))
    return f


def block_tf(Xtr, k):
    keep = np.flatnonzero(np.nanstd(Xtr, 0) > 1e-12)
    rn = rank_tf(Xtr[:, keep]); Z = rn(Xtr[:, keep])
    pca = PCA(min(k, len(keep), len(Z) - 1), random_state=0).fit(Z)
    sd = pca.transform(Z).std(0) + 1e-12
    return lambda X: pca.transform(rn(X[:, keep])) / sd


def fr(Z, lab):
    Z = Z + 1e-6 * np.random.default_rng(11).standard_normal(Z.shape)
    T = minimum_spanning_tree(squareform(pdist(Z))).tocoo()
    m1, m0 = lab.sum(), (~lab).sum()
    R = int(np.sum(lab[T.row] != lab[T.col]))
    return max(0.0, 1.0 - R * (m1 + m0) / (2.0 * m1 * m0))


pats_all = np.unique(PAT)
half = dict(zip(np.random.default_rng(2026).permutation(pats_all), np.arange(len(pats_all)) % 2))
HALF = np.array([half[p] for p in PAT])
KD = {"A": 20}


def d_sets(blocks, sets, drop=None):
    keep = np.ones(len(PT), bool) if drop is None else PAT != drop
    out = {s: 0.0 for s in sets}; tot = 0
    for h in (0, 1):
        te = keep & (HALF == h); tr = keep & (HALF != h)
        if LAB[te].sum() < 5 or (~LAB[te]).sum() < 5 or LAB[tr].sum() < 5:
            continue
        Zb = {b: block_tf(X[tr], KD.get(b, 10))(X[te]) for b, X in blocks.items() if any(b in s for s in sets.values())}
        for s, members in sets.items():
            out[s] += te.sum() * fr(np.hstack([Zb[b] for b in members]), LAB[te])
        tot += te.sum()
    return {s: v / tot for s, v in out.items()}


def shuffle_within(X, seed):
    r = np.random.default_rng(seed); Y = X.copy()
    for p in np.unique(PAT):
        i = np.flatnonzero(PAT == p); Y[i] = X[r.permutation(i)]
    return Y


def run_bound(name, blocks, sets, contrasts, pat_ok=None):
    global PT, LAB, PAT, HALF
    sv = (PT, LAB, PAT, HALF)
    if pat_ok is not None:
        k = np.isin(PAT, pat_ok); PT, LAB, PAT, HALF = PT[k], LAB[k], PAT[k], HALF[k]
        blocks = {b: X[k] for b, X in blocks.items()}
    full = d_sets(blocks, sets)
    pats = np.unique(PAT); jk = [d_sets(blocks, sets, drop=p) for p in pats]
    npat = len(pats); rows = []

    def ci(f):
        est = f(full); v = np.array([f(j) for j in jk]); se = np.sqrt((npat - 1) / npat * ((v - v.mean()) ** 2).sum())
        return est, est - 1.96 * se, est + 1.96 * se
    for s in sets:
        e, lo, hi = ci(lambda d: d[s])
        rows.append({"cohort": cohort, "analysis": name, "quantity": f"D [{s}]", "estimate": e, "lo": lo, "hi": hi,
                     "bacc bound": f"{0.5 + 0.5 * e:.3f}-{0.5 + 0.5 * np.sqrt(e):.3f}", "patients": npat, "pairs": int(LAB.sum())})
    for lab, f in contrasts.items():
        e, lo, hi = ci(f)
        rows.append({"cohort": cohort, "analysis": name, "quantity": lab, "estimate": e, "lo": lo, "hi": hi, "bacc bound": "",
                     "patients": npat, "pairs": int(LAB.sum())})
    PT, LAB, PAT, HALF = sv
    df = pd.DataFrame(rows)
    for r in df.itertuples():
        log(f"{name} | {r.quantity}: {r.estimate:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] {r._7} ({r.patients} patients, {r.pairs} pairs)")
    return df


def null_sets(base, new, nsh=5):
    sets = {base: [base], new: [new], f"{base} + {new}": [base, new], f"{base} + time since segment start": [base, "tss"]}
    for i in range(nsh):
        sets[f"{base} + {new} (shuffled {i})"] = [base, f"{new}#{i}"]
    con = {f"dD = D[{base} + {new}] - D[{base}]": lambda d: d[f"{base} + {new}"] - d[base],
           "dD null (shuffled, mean of 5)": lambda d: np.mean([d[f"{base} + {new} (shuffled {i})"] for i in range(nsh)]) - d[base],
           "net dD = dD - dD null": lambda d: d[f"{base} + {new}"] - np.mean([d[f"{base} + {new} (shuffled {i})"] for i in range(nsh)]),
           f"dD time since segment start = D[{base} + tss] - D[{base}]": lambda d: d[f"{base} + time since segment start"] - d[base]}
    return sets, con


TSS = np.log1p(seg_pos * 0.5)[:, None]
results = []
if cohort in ("twente", "tdcsfog"):
    cue = np.zeros(n, bool); dsc = np.full(n, np.nan); acue = np.zeros(n, bool); have_a = True
    for s in np.unique(subj):
        cands = [os.path.join(m3.CK, f"fold_AG4_pre8_seed{SEED}_{s}.pkl")] if cohort == "twente" else \
                [os.path.join(ORIG_OUT, cohort, "checkpoints", f"fold_F4_pre8_seed{SEED}_{s}.pkl")] + \
                [os.path.join(ROOT, d, "results_mx4", cohort, "checkpoints", f"fold_F4_pre8_seed{SEED}_{s}.pkl") for d in ("to_laptopA_2", "to_laptopA")]
        d = pickle.load(open([p for p in cands if os.path.exists(p)][0], "rb"))
        te = d["test_idx"]; assert np.all(subj[te] == s)
        cue[te] = m3.Ev(meta, y2, te).hyst(d["test_score"], *d["th"]); dsc[te] = d["test_score"]
        ac = [os.path.join(ROOT, "results_mx5", cohort, "checkpoints", f"fold_seed{SEED}_{s}.pkl"),
              os.path.join(ROOT, "to_laptopA_2", "results_mx5", cohort, "checkpoints", f"fold_seed{SEED}_{s}.pkl")]
        ac = [p for p in ac if os.path.exists(p)]
        if ac:
            a = pickle.load(open(ac[0], "rb")); acue[a["test_idx"]] = m3.Ev(meta, y2, a["test_idx"]).hyst(a["test_score"], *a["th"])
        else:
            have_a = False
    ok = ~np.isnan(dsc)
    log(f"D held-out scores: AUC FoG vs non-FoG {roc_auc_score(y2[ok] == 2, dsc[ok]):.3f}, cue-on {100 * cue.mean():.1f}%, A cues available: {have_a}")
    first = ev.first
    rs = cue & ~(np.r_[False, cue[:-1]] & ~first)
    idx = np.arange(n)
    last_rs = np.maximum.accumulate(np.where(rs, idx, -1))
    last_on = np.maximum.accumulate(np.where(cue, idx, -1))
    in_seg = lambda j: j >= ev.seg_start
    CAP = 1200
    t_start = np.where((last_rs >= 0) & in_seg(last_rs), idx - last_rs, CAP).clip(0, CAP) * 0.5
    t_end = np.where(cue, 0, np.where((last_on >= 0) & in_seg(last_on), idx - last_on, CAP)).clip(0, CAP) * 0.5
    crs = np.r_[0, np.cumsum(rs)]
    cnt = [crs[idx + 1] - crs[np.maximum(idx + 1 - k, ev.seg_start)] for k in (240, 600, 1200)]
    HIST = np.column_stack([t_start, *cnt, t_end]).astype(float)
    hp = HIST[PT]
    log(f"pair windows: no earlier cue run in segment {100 * np.mean(t_start[PT] >= CAP * 0.5):.1f}%, segment position < 10 min {100 * np.mean(seg_pos[PT] < 1200):.1f}%, D cue on at the window: pre {100 * cue[pp].mean():.1f}% / matched neg {100 * cue[nn].mean():.1f}%")
    blocks = {"A": F4[PT], "history": hp, "tss": TSS[PT]}
    for i in range(5):
        blocks[f"history#{i}"] = shuffle_within(hp, 100 + i)
    sets, con = null_sets("A", "history")
    results.append(run_bound("A vs A + D-cue history", blocks, sets, con))
    gap = np.where(ev.pe >= 0, ev.es - ev.pe, 10 ** 9)
    clus = gap <= 120
    log(f"evaluation onsets (with a 1-4 s pair): {len(on)}, in a cluster (previous episode ended within 60 s): {int(clus[on].sum())} ({100 * clus[on].mean():.1f}%); all onsets: {len(ev.es)}, in a cluster {int(clus.sum())}")
    aud = []
    for nm, c in (("D", cue), ("A (mx5 operating point)", acue if have_a else None)):
        if c is None:
            continue
        bk = np.where(ev.back >= 0, c[np.maximum(ev.back, 0)], False)
        streak = np.cumprod(bk, axis=1).sum(1)
        lead1 = ev.has_pre & bk[:, 0] & (streak >= 2) & (streak <= m3.PRE_W)
        start = ev.es - streak
        carry = lead1 & (ev.pe >= 0) & (start <= ev.pe - 1)
        for setn, msk in (("all onsets", np.ones(len(ev.es), bool)), ("clustered onsets", clus), ("evaluation onsets", np.isin(np.arange(len(ev.es)), on))):
            aud.append({"cohort": cohort, "cue": nm, "onsets": setn, "n": int(msk.sum()), "timely_lead1 credited": int((lead1 & msk).sum()),
                        "credited by a carry-over run": int((carry & msk).sum())})
    aud = pd.DataFrame(aud); log("timely-rule audit\n" + aud.to_string(index=False))
    aud.to_csv(os.path.join(OUTD, f"{cohort}__info_timely_audit.csv"), index=False)
elif cohort == "multimodal":
    from li_io import read_task, subject_from_folder
    from paths import LI_RAW_ROOT
    W = Wn; L = 2 * fs
    PH = {"EEG": np.full((len(PT), 125), np.nan), "EOG": np.full((len(PT), 2), np.nan), "EMG": np.full((len(PT), 8), np.nan), "SC": np.full((len(PT), 3), np.nan)}
    where = {}
    for i, j in enumerate(PT):
        where.setdefault((meta.subject[j], meta.seg[j]), []).append((i, int(meta.pos[j])))
    fr_ = np.fft.rfftfreq(L, 1 / fs); hann = np.hanning(L)
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    run_no, nseg_ok, sc_valid = {}, 0, {}
    for f in sorted(glob.glob(os.path.join(LI_RAW_ROOT, "**", "task_*.txt"), recursive=True)):
        s = subject_from_folder(os.path.relpath(os.path.dirname(f), LI_RAW_ROOT), {})
        arr = read_task(f)
        if arr.shape[1] != 60:
            continue
        run_no[s] = run_no.get(s, 0) + 1
        zero = lambda a: np.mean(np.all(np.abs(a) < 1e-12, axis=1))
        base = 31 if (zero(arr[:, 31:34]) < 0.5 or zero(arr[:, 38:41]) >= 0.5) else 38
        lab = np.where(arr[:, -1] > 0.5, 2, 1); lab[np.all(np.abs(arr[:, base:base + 3]) < 1e-12, axis=1)] = 0
        sc_valid[s] = sc_valid.get(s, True) and zero(arr[:, 58:59]) < 0.5
        for k, (a, b) in enumerate(m4.runs_of(lab != 0)):
            if b - a < 3 * W:
                continue
            seg = run_no[s] * 100000 + k
            if (s, seg) not in sig:
                continue
            assert len(sig[(s, seg)]) == (b - a) // W * W
            nseg_ok += 1
            for i, q in where.get((s, seg), []):
                e = a + (q + 1) * W; x = arr[max(a, e - L):e]
                if len(x) < L:
                    continue
                spec = np.abs(np.fft.rfft((x[:, 1:26] - x[:, 1:26].mean(0)) * hann[:, None], axis=0)) ** 2
                PH["EEG"][i] = np.log(np.concatenate([spec[(fr_ >= lo) & (fr_ < hi)].mean(0) for lo, hi in bands]) + 1e-12)
                eo = x[:, 28] - x[:, 28].mean(); se = np.abs(np.fft.rfft(eo * hann)) ** 2
                PH["EOG"][i] = [np.log(eo.std() + 1e-12), np.log(se[(fr_ >= 0.5) & (fr_ < 4)].mean() + 1e-12)]
                em = x[:, [26, 27, 29, 30]] - x[:, [26, 27, 29, 30]].mean(0)
                sm = np.abs(np.fft.rfft(em * hann[:, None], axis=0)) ** 2; band = (fr_ >= 20) & (fr_ <= 249)
                cs = np.cumsum(sm[band], 0); mf = fr_[band][np.argmax(cs >= cs[-1:] / 2, axis=0)]
                PH["EMG"][i] = np.r_[np.log(em.std(0) + 1e-12), mf]
                x4 = arr[max(a, e - 2 * L):e, 58]; tt = np.arange(len(x4)) / fs
                PH["SC"][i] = [x[:, 58].mean(), np.polyfit(tt, x4, 1)[0], np.log(x[:, 58].std() + 1e-12)]
    log(f"segments matched: {nseg_ok}; SC valid by subject: {sc_valid}; pair points with physiology: {int((~np.isnan(PH['EEG'][:, 0])).sum())} of {len(PT)}")
    okp = ~np.isnan(PH["EEG"][:, 0])
    assert okp.all()
    sc_pats = [p for p in np.unique(PAT) if sc_valid.get(subj[PT][PAT == p][0], False)]
    PH["physiology (EEG+EOG+EMG+SC)"] = np.hstack([PH["EEG"], PH["EOG"], PH["EMG"], PH["SC"]])
    for mod, X in PH.items():
        blocks = {"A": F4[PT], mod: X, "tss": TSS[PT]}
        for i in range(5):
            blocks[f"{mod}#{i}"] = shuffle_within(X, 100 + i)
        sets, con = null_sets("A", mod)
        results.append(run_bound(f"A vs A + {mod}", blocks, sets, con, pat_ok=sc_pats if "SC" in mod else None))
elif cohort == "daphnet":
    cfg = Config(fs=fs, causal_filter=True); W = Wn
    LOC = {"ankle": [1, 2, 3], "thigh": [4, 5, 6], "trunk": [7, 8, 9]}
    raw = {}
    for path in sorted(glob.glob(os.path.join(DAPHNET_RAW, "S*R*.txt"))):
        a = pd.read_csv(path, sep=r"\s+", header=None).to_numpy(float)
        nm = os.path.basename(path); raw[(int(nm[1:3]), int(nm[4:6]))] = a
    LF = {}
    for loc, ch in LOC.items():
        wins = np.zeros((n, W, 3), np.float32)
        for (s, seg), ix in meta.groupby(["subject", "seg"], sort=False).indices.items():
            a = raw[(s, seg // 100000)]; lab = a[:, 10].astype(int)
            r0, r1 = m4.runs_of(lab != 0)[seg % 100000]
            x = bandpass(a[r0:r1, ch], cfg)[:(r1 - r0) // W * W].astype(np.float32)
            if loc == "ankle":
                assert np.allclose(x, sig[(s, seg)][:, :3], atol=1e-3)
            wins[ix] = x.reshape(-1, W, 3)[meta["pos"].to_numpy()[ix]]
        LF[loc] = m3.context(fast_extract(wins, cfg).astype(np.float32), meta)
        del wins
    log("ankle features reproduce A's features:", np.allclose(LF["ankle"], F4, atol=1e-3))
    blocks = {"A": LF["ankle"][PT], "thigh": LF["thigh"][PT], "trunk": LF["trunk"][PT], "tss": TSS[PT]}
    KD.update({"thigh": 20, "trunk": 20})
    blocks["thigh+trunk"] = np.hstack([blocks["thigh"], blocks["trunk"]])
    for i in range(5):
        blocks[f"thigh+trunk#{i}"] = shuffle_within(blocks["thigh+trunk"], 100 + i)
    KD.update({"thigh+trunk": 20, **{f"thigh+trunk#{i}": 20 for i in range(5)}})
    sets, con = null_sets("A", "thigh+trunk")
    sets.update({"thigh": ["thigh"], "trunk": ["trunk"], "A + thigh": ["A", "thigh"], "A + trunk": ["A", "trunk"], "all three (A + thigh + trunk)": ["A", "thigh", "trunk"]})
    con.update({"dD all three - ankle": lambda d: d["all three (A + thigh + trunk)"] - d["A"], "dD thigh - ankle": lambda d: d["thigh"] - d["A"],
                "dD trunk - ankle": lambda d: d["trunk"] - d["A"]})
    results.append(run_bound("ankle (A) vs other locations", blocks, sets, con))
pd.concat(results).to_csv(os.path.join(OUTD, f"{cohort}__info_bound.csv"), index=False)
log("saved", os.path.join(OUTD, f"{cohort}__info_bound.csv"))
