import os, time
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "devcheck_info.py")).read()
exec(_src[:_src.index("def null_sets(")])
from scipy.signal import butter, sosfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

HZ = (2, 5, 10)
FS = m4.COHORTS[cohort]["fs"]
DET = np.load(os.path.join(ORIG_OUT, cohort, "checkpoints", "features_DET.npy"), mmap_mode="r"); assert DET.shape[0] == n
SUBJ, SEG, POS = meta.subject.to_numpy(), meta.seg.to_numpy(), meta.pos.to_numpy()
log(f"pairs {int(LAB.sum())}, patients {len(np.unique(PAT))}")


def raw_signals(keys):
    W = FS // 2; out = {}
    for r in m4.COHORTS[cohort]["load"]():
        for k, (a, b) in enumerate(m4.runs_of(r["lab"] != 0)):
            if b - a < 3 * W:
                continue
            key = (r["subject"], r["run"] * 100000 + k)
            if key in keys:
                out[key] = r["x"][a:b][:((b - a) // W) * W].astype(np.float64)
    return out


def stats(v, rate, e, onset_ok=True):
    row = []
    on = v > 0
    for h in HZ:
        s = slice(max(0, e - h * FS), e)
        row += [np.abs(rate[s]).mean(), np.abs(rate[s]).max(), abs(rate[s].sum()) / FS, on[s].mean()]
    st = np.flatnonzero(on[:e] & ~np.r_[False, on[:e - 1]])
    row += [min(10.0, (e - st[-1]) / FS) if len(st) else 10.0, float(on[e - 1])]
    return row


def blocks_for(rows, raw):
    lp_g, lp_y, hp_y = butter(2, 0.3, fs=FS, output="sos"), butter(2, 1.5, fs=FS, output="sos"), butter(1, 0.05, btype="highpass", fs=FS, output="sos")
    T, G = [], []
    for r in rows:
        x = raw[(SUBJ[r], SEG[r])]; end = (POS[r] + 1) * (FS // 2); a = max(0, end - 40 * FS); xr = x[a:end]; e = end - a
        g = sosfilt(lp_g, xr[:, :3], axis=0); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
        for src, out in (((xr[:, 3:6] * g).sum(1), T), (np.linalg.norm(xr[:, 3:6], axis=1), G)):
            rate = sosfilt(lp_y, sosfilt(hp_y, src)) if out is T else sosfilt(lp_y, src)
            m = np.abs(rate); thr = np.array([2 * np.median(m[max(0, i - 30 * FS):i + 1]) for i in range(0, len(m), FS // 2)]).repeat(FS // 2)[:len(m)]
            out.append(stats(m - thr, rate, e))
    return np.nan_to_num(np.array(T)), np.nan_to_num(np.array(G))


t1 = time.time(); raw = raw_signals({(SUBJ[r], SEG[r]) for r in PT}); t2 = time.time()
TB, GB = blocks_for(PT, raw); t_s = (time.time() - t2) / len(PT)
log(f"turn block {TB.shape}, {1000 * t_s:.1f} ms per window (raw load {t2 - t1:.0f} s); share of pairs turning now: pre {TB[LAB, -1].mean():.2f}, non-FoG {TB[~LAB, -1].mean():.2f}")
blocks = {"A": F4[PT], "DET": np.nan_to_num(np.asarray(DET[PT], np.float64)), "T": TB, "G": GB}
for i in range(5):
    blocks[f"T#{i}"] = shuffle_within(TB, 100 + i)
sets = {"A + DET": ["A", "DET"], "A + DET + T": ["A", "DET", "T"], "A + DET + G": ["A", "DET", "G"], "A + DET + G + T": ["A", "DET", "G", "T"], "T": ["T"], "G": ["G"]}
for i in range(5):
    sets[f"A + DET + T (shuffled {i})"] = ["A", "DET", f"T#{i}"]
nul = lambda d: np.mean([d[f"A + DET + T (shuffled {i})"] for i in range(5)])
con = {"dD T = D[A + DET + T] - D[A + DET]": lambda d: d["A + DET + T"] - d["A + DET"],
       "net dD T = D[A + DET + T] - shuffled null": lambda d: d["A + DET + T"] - nul(d),
       "dD G = D[A + DET + G] - D[A + DET]": lambda d: d["A + DET + G"] - d["A + DET"],
       "dD T beyond G = D[A + DET + G + T] - D[A + DET + G]": lambda d: d["A + DET + G + T"] - d["A + DET + G"]}
res = [run_bound("turn block, 1-4 s pairs", blocks, sets, con)]
auc = {}
for nm, X in (("A + DET", np.hstack([blocks["A"], blocks["DET"]])), ("A + DET + G", np.hstack([blocks["A"], blocks["DET"], GB])), ("A + DET + T", np.hstack([blocks["A"], blocks["DET"], TB]))):
    sc = np.zeros(len(PT))
    for tr, te in GroupKFold(5).split(X, LAB, PAT):
        sc[te] = RandomForestClassifier(300, min_samples_leaf=5, n_jobs=3, random_state=SEED).fit(X[tr], LAB[tr]).predict_proba(X[te])[:, 1]
    auc[nm] = roc_auc_score(LAB, sc)
log("out-of-patient pair AUC: " + "; ".join(f"{k} {v:.3f}" for k, v in auc.items()))
out = pd.concat(res + [pd.DataFrame([{"cohort": cohort, "analysis": "pair AUC (GroupKFold-5 RF)", "quantity": k, "estimate": v} for k, v in auc.items()]
                                    + [{"cohort": cohort, "analysis": "cost", "quantity": "ms per window (40 s slice)", "estimate": 1000 * t_s},
                                       {"cohort": cohort, "analysis": "pairs", "quantity": "pairs / patients", "estimate": int(LAB.sum()), "lo": len(np.unique(PAT))}])])
out.to_csv(os.path.join(OUTD, f"{cohort}__turn_bound.csv"), index=False); log("saved")
