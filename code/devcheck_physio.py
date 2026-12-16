import os, sys
sys.argv = [sys.argv[0], "multimodal"]
ROOT = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(ROOT, "devcheck_info.py")).read()
exec(_src[:_src.index('\nif cohort in ("twente", "tdcsfog"):')])
from scipy.signal import butter, sosfilt, find_peaks
from li_io import read_task
from paths import LI_RAW_ROOT
CH = {"A": {"R-TA": 26, "L-TA": 27, "ECG": 29, "R-GS": 30}, "B": {"L-TA": 26, "R-TA": 27, "ECG": 29, "R-GS": 30},
      "C": {"R-TA": 26, "R-GS": 27, "ECG": 29, "L-TA": 30}, "D": {"L-TA": 26, "R-TA": 27, "R-GS": 29, "ECG": 30}}
ORDER = {"001": "A", "002": "A", "006": "A", "007": "A", "008/OFF_1": "A", "003": "B", "004": "B", "005": "B", "010": "B",
         "011": "B", "012": "B", "008/OFF_2": "C", "009": "D"}
EEG = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "P7", "P8", "FZ", "CZ", "PZ", "FC1", "FC2",
       "CP1", "CP2", "FC5", "FC6", "CP5", "CP6"]
REG = {"frontal": ["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"], "fronto-central": ["FC1", "FC2", "FC5", "FC6"],
       "central": ["C3", "C4", "CZ"], "centro-parietal": ["CP1", "CP2", "CP5", "CP6"], "parietal": ["P3", "P4", "P7", "P8", "PZ"],
       "occipital": ["O1", "O2"]}
BANDS = {"theta": (4, 8), "alpha": (8, 13), "low beta": (13, 20), "high beta": (20, 30)}
W = Wn; L = 2 * fs; L8 = 8 * fs
fr_ = np.fft.rfftfreq(L, 1 / fs); hann = np.hanning(L)
env_sos = butter(2, 6, "low", fs=fs, output="sos"); ecg_sos = butter(2, [5, 20], "band", fs=fs, output="sos")
NF = {"EEG regional band power": 24, "EMG envelope + co-contraction": 8, "SC level + slope": 4, "ECG heart rate": 3}
PH = {k: np.full((len(PT), v), np.nan) for k, v in NF.items()}
where = {}
for i, j in enumerate(PT):
    where.setdefault((meta.subject[j], meta.seg[j]), []).append((i, int(meta.pos[j])))
run_no, sc_valid, nseg, ecg_chk, io_chk = {}, {}, 0, [], []
for f in sorted(glob.glob(os.path.join(LI_RAW_ROOT, "**", "task_*.txt"), recursive=True)):
    rel = os.path.relpath(os.path.dirname(f), LI_RAW_ROOT).replace("\\", "/")
    s = int(rel[:3]); arr = read_task(f)
    if arr.shape[1] != 60:
        continue
    run_no[s] = run_no.get(s, 0) + 1
    zero = lambda a: np.mean(np.all(np.abs(a) < 1e-12, axis=1))
    base = 31 if (zero(arr[:, 31:34]) < 0.5 or zero(arr[:, 38:41]) >= 0.5) else 38
    lab = np.where(arr[:, -1] > 0.5, 2, 1); lab[np.all(np.abs(arr[:, base:base + 3]) < 1e-12, axis=1)] = 0
    sc_valid[s] = sc_valid.get(s, True) and zero(arr[:, 58:59]) < 0.5
    ch = CH[ORDER[rel]]
    seg_x = arr[: min(len(arr), 60 * fs)]
    for nm, c in (("ECG", ch["ECG"]), ("R-TA", ch["R-TA"])):
        v = sosfilt(ecg_sos, seg_x[:, c]) ** 2; v = v - v.mean()
        ac = np.correlate(v[::5], v[::5], "full")[len(v[::5]) - 1:]; lg = np.arange(len(ac)) * 5 / fs
        k = (lg >= 0.4) & (lg <= 1.5)
        ecg_chk.append({"folder": rel, "task": os.path.basename(f), "column": nm, "peak autocorr 0.4-1.5 s": ac[k].max() / ac[0], "lag s": lg[k][ac[k].argmax()]})
    io_chk.append({"folder": rel, "task": os.path.basename(f), "IO column all zero": zero(arr[:, 28:29]) > 0.99, "IO sd": arr[:, 28].std()})
    for k, (a, b) in enumerate(m4.runs_of(lab != 0)):
        if b - a < 3 * W:
            continue
        seg = run_no[s] * 100000 + k
        if (s, seg) not in sig:
            continue
        assert len(sig[(s, seg)]) == (b - a) // W * W
        nseg += 1
        envs = {nm: sosfilt(env_sos, np.abs(arr[a:b, c])) for nm, c in ch.items() if nm != "ECG"}
        ecg_f = sosfilt(ecg_sos, arr[a:b, ch["ECG"]])
        for i, q in where.get((s, seg), []):
            e = (q + 1) * W
            if e < L:
                continue
            x = arr[a + e - L:a + e]
            spec = np.abs(np.fft.rfft((x[:, 1:26] - x[:, 1:26].mean(0)) * hann[:, None], axis=0)) ** 2
            tot = spec[(fr_ >= 1) & (fr_ < 45)].sum(0) + 1e-12
            bp = {bn: spec[(fr_ >= lo) & (fr_ < hi)].sum(0) / tot for bn, (lo, hi) in BANDS.items()}
            PH["EEG regional band power"][i] = [np.log(np.mean([bp[bn][EEG.index(c)] for c in cs]) + 1e-12) for cs in REG.values() for bn in BANDS]
            en = {nm: v[e - L:e] for nm, v in envs.items()}
            e8 = {nm: v[max(0, e - 2 * L):e] for nm, v in envs.items()}
            tt = np.arange(len(e8["R-TA"])) / fs
            ta, gs = np.clip(en["R-TA"], 0, None), np.clip(en["R-GS"], 0, None)
            cci = 2 * np.minimum(ta, gs).sum() / (ta.sum() + gs.sum() + 1e-12)
            PH["EMG envelope + co-contraction"][i] = [np.log(en[m_].mean() + 1e-12) for m_ in ("R-TA", "L-TA", "R-GS")] + \
                [np.polyfit(tt, np.log(np.clip(e8[m_], 1e-9, None)), 1)[0] for m_ in ("R-TA", "L-TA", "R-GS")] + \
                [cci, np.log(en["R-TA"].mean() + 1e-12) - np.log(en["L-TA"].mean() + 1e-12)]
            s4 = arr[a + max(0, e - 2 * L):a + e, 58]; s8 = arr[a + max(0, e - L8):a + e, 58]
            PH["SC level + slope"][i] = [x[:, 58].mean(), np.polyfit(np.arange(len(s4)) / fs, s4, 1)[0],
                                         np.polyfit(np.arange(len(s8)) / fs, s8, 1)[0], np.log(np.diff(s4).std() + 1e-12)]
            eg = ecg_f[max(0, e - L8):e] ** 2
            pk, _ = find_peaks(eg, distance=int(0.33 * fs), height=np.quantile(eg, 0.98) * 0.3)
            rr = np.diff(pk) / fs
            rr = rr[(rr > 0.33) & (rr < 1.6)]
            if len(rr) >= 3:
                PH["ECG heart rate"][i] = [60 / np.median(rr), np.log(np.sqrt(np.mean(np.diff(rr) ** 2)) + 1e-4),
                                           60 / np.median(rr[-3:]) - 60 / np.median(rr)]
ecg_chk = pd.DataFrame(ecg_chk); io_chk = pd.DataFrame(io_chk)
log("channel check (squared 5-20 Hz signal; ECG should show a strong 0.4-1.5 s periodicity, TA should not):\n" +
    ecg_chk.groupby(["folder", "column"])[["peak autocorr 0.4-1.5 s", "lag s"]].median().round(3).to_string())
log("IO (EOG) column by folder:\n" + io_chk.groupby("folder")[["IO column all zero", "IO sd"]].agg({"IO column all zero": "mean", "IO sd": "median"}).round(4).to_string())
ecg_chk.to_csv(os.path.join(OUTD, "multimodal__physio_channel_check.csv"), index=False)
for k, X in PH.items():
    log(f"{k}: pair points with values {int((~np.isnan(X[:, 0])).sum())} of {len(PT)}")
sc_pats = [p for p in np.unique(PAT) if sc_valid.get(subj[PT][PAT == p][0], False)]
hr_ok = ~np.isnan(PH["ECG heart rate"][:, 0])
hr_pats = [p for p in np.unique(PAT) if hr_ok[PAT == p].mean() >= 0.9]
PH["ECG heart rate"] = np.where(np.isnan(PH["ECG heart rate"]), np.nanmedian(PH["ECG heart rate"], 0), PH["ECG heart rate"])
PH["all physiology (specific)"] = np.hstack([PH[k] for k in NF])
results = []
for mod, X in PH.items():
    blocks = {"A": F4[PT], mod: X, "tss": TSS[PT]}
    for i in range(5):
        blocks[f"{mod}#{i}"] = shuffle_within(X, 100 + i)
    sets, con = null_sets("A", mod)
    ok = sc_pats if mod in ("SC level + slope", "all physiology (specific)") else hr_pats if mod == "ECG heart rate" else None
    if mod == "all physiology (specific)":
        ok = [p for p in sc_pats if p in hr_pats]
    results.append(run_bound(f"A vs A + {mod}", blocks, sets, con, pat_ok=ok))
out = pd.concat(results)
nr = out[out.quantity == "net dD = dD - dD null"].copy()
nr["MDE (80% power)"] = 2.8 * (nr.hi - nr.lo) / 3.92
log("net dD with MDE:\n" + nr[["analysis", "estimate", "lo", "hi", "MDE (80% power)", "patients", "pairs"]].round(3).to_string(index=False))
out.to_csv(os.path.join(OUTD, "multimodal__info_bound_physio.csv"), index=False)
log("saved", os.path.join(OUTD, "multimodal__info_bound_physio.csv"))
