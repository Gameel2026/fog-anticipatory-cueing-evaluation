import os, time
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "devcheck_info.py")).read()
exec(_src[:_src.index("def null_sets(")])
from scipy.signal import butter, sosfilt, find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
import mx_det

HZ = (5, 10, 30)
TW = cohort == "twente"
GROUPS = [[0, 1, 2], [3, 4, 5]] if TW else m4.COHORTS[cohort]["groups"]
DETF = os.path.join(m3.CK, "features_DET.npy") if TW else os.path.join(ORIG_OUT, cohort, "checkpoints", "features_DET.npy")
DET = np.load(DETF, mmap_mode="r"); assert DET.shape[0] == n
SUBJ, SEG, POS = meta.subject.to_numpy(), meta.seg.to_numpy(), meta.pos.to_numpy()


def raw_twente(keys):
    out = {}
    for subj, f in enumerate(sorted(glob.glob(os.path.join(m3.TWENTE, "PD*_AllActivities_FOG.npz"))), start=1):
        if not any(k[0] == subj for k in keys):
            continue
        d = np.load(f, allow_pickle=True); af = np.array([m3.meta_fields(s) for s in d["Metadata"]])
        for s, (x, acts, eps, L) in enumerate(m3.restore(d["xTensor"], d["yTensor"].astype(int), af[:, 0], af[:, 1])):
            if (subj, s) in keys:
                out[(subj, s)] = np.asarray(x[:(L // m3.W) * m3.W], np.float64)
    return out


def peaks(f, fs, dist):
    pk, pr = find_peaks(f, distance=max(1, int(dist * fs)))
    h = f[pk]; ok = np.zeros(len(pk), bool)
    for i, t in enumerate(pk):
        ref = np.median(h[(pk > t - 30 * fs) & (pk <= t)])
        ok[i] = h[i] >= 0.3 * ref and h[i] > 0
    return pk[ok], h[ok]


def ev_feats(t, h, end, fs, hz, mag=None, asym=False):
    k = t > end - hz * fs; tt, hh = t[k], h[k]; out = [len(tt) * 60.0 / hz]
    if len(tt) >= 3:
        d = np.diff(tt) / fs; ix = np.arange(len(d)); md = d.mean()
        out += [md, d.std() / md, np.polyfit(ix, d, 1)[0] / md, hh.mean(), np.polyfit(np.arange(len(hh)), hh, 1)[0] / (hh.mean() + 1e-12)]
        if asym:
            out.append(abs(d[0::2].mean() - d[1::2].mean()) / md if len(d) >= 4 else -1.0)
    else:
        out += [-1.0] * (5 + asym)
    out.append((end - tt[-1]) / fs if len(tt) else float(hz))
    if mag is not None:
        seg = mag[max(0, end - hz * fs):end]; thr = 0.5 * np.median(h) if len(h) else np.inf
        out.append(float((seg > thr).mean()))
    return out


def stride_block(rows, raw=None):
    fs = m3.FS if TW else m4.COHORTS[cohort]["fs"]; Wn_ = fs // 2
    bp = butter(2, (0.5, 3.0), btype="bandpass", fs=fs, output="sos")
    lp_g, lp_y, hp_y = (butter(2, 0.3, fs=fs, output="sos"), butter(2, 1.5, fs=fs, output="sos"), butter(1, 0.05, btype="highpass", fs=fs, output="sos"))
    F, cnt = [], []
    for r in rows:
        x = sig[(SUBJ[r], SEG[r])]; end = (POS[r] + 1) * Wn_; a = max(0, end - 40 * fs)
        if TW:
            mag = np.linalg.norm(x[a:end, 3:6].astype(np.float64), axis=1); f = sosfilt(bp, mag); t, h = peaks(f, fs, 0.6)
        else:
            f = sosfilt(bp, x[a:end, 0].astype(np.float64)); t, h = peaks(f, fs, 0.3)
        e = end - a; row = []
        for hz in HZ:
            row += ev_feats(t, h, e, fs, hz, f if TW else None, asym=not TW)
        if TW:
            xr = raw[(SUBJ[r], SEG[r])][a:end]; g = sosfilt(lp_g, xr[:, :3], axis=0); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
            yaw = np.abs(sosfilt(lp_y, sosfilt(hp_y, (xr[:, 3:6] * g).sum(1))))
            m = lambda s, e2=0: yaw[max(0, e - e2 * fs - s * fs):e - e2 * fs].mean() if e - e2 * fs > 0 else 0.0
            row += [m(2), m(5), m(10), yaw[max(0, e - 5 * fs):e].max(), m(2) - m(8, 2)]
        F.append(row); cnt.append(int((t > e - 30 * fs).sum()))
    return np.nan_to_num(np.array(F, np.float64), nan=-1.0), np.array(cnt)


def lh_block(rows):
    nf = F4.shape[1] // 3; Fw = F4[:, :nf]; out = []
    cols = lambda gi, j: [(sum(len(g) for g in GROUPS[:gi]) + a) * 24 + j for a in range(len(GROUPS[gi]))]
    V = []
    for gi in range(len(GROUPS)):
        for q, j in mx_det.QJ.items():
            v = Fw[:, cols(gi, j)].mean(1); V.append(np.log(np.abs(v) + 1e-8) if q in mx_det.LOGQ else v)
    V = np.column_stack(V)
    for r in rows:
        row = []
        for w in (20, 60):
            lo = max(ev.seg_start[r], r - w + 1); seg = V[lo:r + 1]; ix = np.arange(len(seg)) - (len(seg) - 1) / 2
            row += list(seg.mean(0)) + list((seg * ix[:, None]).sum(0) / max((ix ** 2).sum(), 1e-12))
        out.append(row)
    return np.array(out, np.float64)


TSS = np.log1p(seg_pos * 0.5)[:, None]
t1 = time.time()
raw = raw_twente({(SUBJ[r], SEG[r]) for r in PT}) if TW else None
if TW:
    k0 = next(iter(raw)); log("raw acc magnitude median", float(np.median(np.linalg.norm(raw[k0][:, :3], axis=1))))
t2 = time.time(); S, CNT = stride_block(PT, raw); t_s = (time.time() - t2) / len(PT)
LH = lh_block(PT)
log(f"stride block {S.shape}, {1000 * t_s:.1f} ms per window (raw load {t2 - t1:.0f} s); strides/steps in 30 s: median {np.median(CNT):.0f}, pairs with < 3 events: {(CNT < 3).mean():.1%}")
blocks = {"A": F4[PT], "DET": np.nan_to_num(np.asarray(DET[PT], np.float64)), "LH": LH, "S": S, "tss": TSS[PT]}
for i in range(5):
    blocks[f"S#{i}"] = shuffle_within(S, 100 + i)
sets = {"A": ["A"], "A + DET": ["A", "DET"], "A + DET + S": ["A", "DET", "S"], "A + DET + LH": ["A", "DET", "LH"], "A + DET + LH + S": ["A", "DET", "LH", "S"], "S": ["S"], "LH": ["LH"]}
for i in range(5):
    sets[f"A + DET + S (shuffled {i})"] = ["A", "DET", f"S#{i}"]
nul = lambda d: np.mean([d[f"A + DET + S (shuffled {i})"] for i in range(5)])
con = {"dD DET = D[A + DET] - D[A]": lambda d: d["A + DET"] - d["A"],
       "dD S = D[A + DET + S] - D[A + DET]": lambda d: d["A + DET + S"] - d["A + DET"],
       "dD S null (shuffled, mean of 5)": lambda d: nul(d) - d["A + DET"],
       "net dD S = dD S - null": lambda d: d["A + DET + S"] - nul(d),
       "dD LH = D[A + DET + LH] - D[A + DET]": lambda d: d["A + DET + LH"] - d["A + DET"],
       "dD S beyond LH = D[A + DET + LH + S] - D[A + DET + LH]": lambda d: d["A + DET + LH + S"] - d["A + DET + LH"]}
res = [run_bound("stride block, 1-4 s pairs", blocks, sets, con)]
full30 = np.r_[seg_pos[pp] >= 59, seg_pos[nn] >= 59]
keep = full30[:len(pp)] & full30[len(pp):]
log(f"pairs with a full 30 s of history: {keep.sum()} of {len(pp)}")
if keep.sum() >= 100:
    m = np.r_[keep, keep]; sv = (PT, LAB, PAT, HALF); PT, LAB, PAT, HALF = PT[m], LAB[m], PAT[m], HALF[m]
    res.append(run_bound("stride block, 1-4 s pairs with 30 s history", {b: X[m] for b, X in blocks.items()}, sets, con)); PT, LAB, PAT, HALF = sv
gkf = GroupKFold(5); auc = {}
for nm, X in (("A + DET", np.hstack([blocks["A"], blocks["DET"]])), ("A + DET + S", np.hstack([blocks["A"], blocks["DET"], S])), ("A + DET + LH", np.hstack([blocks["A"], blocks["DET"], LH])), ("A + DET + LH + S", np.hstack([blocks["A"], blocks["DET"], LH, S]))):
    sc = np.zeros(len(PT))
    for tr, te in gkf.split(X, LAB, PAT):
        sc[te] = RandomForestClassifier(300, min_samples_leaf=5, n_jobs=3, random_state=SEED).fit(X[tr], LAB[tr]).predict_proba(X[te])[:, 1]
    auc[nm] = roc_auc_score(LAB, sc)
log("out-of-patient pair AUC: " + "; ".join(f"{k} {v:.3f}" for k, v in auc.items()))
out = pd.concat(res); out = pd.concat([out, pd.DataFrame([{"cohort": cohort, "analysis": "pair AUC (GroupKFold-5 RF)", "quantity": k, "estimate": v} for k, v in auc.items()]
                                                          + [{"cohort": cohort, "analysis": "cost", "quantity": "ms per window (naive, 40 s slice)", "estimate": 1000 * t_s},
                                                             {"cohort": cohort, "analysis": "cost", "quantity": "median events in 30 s", "estimate": float(np.median(CNT))}])])
out.to_csv(os.path.join(OUTD, f"{cohort}__stride_bound.csv"), index=False); log("saved")
