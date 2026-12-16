import os
import numpy as np

H = 16
QJ = {"rms": 13, "std": 7, "loco": 14, "frz": 15, "ratio": 16, "meanf": 18, "peakf": 23}
LOGQ = {"rms", "std", "loco", "frz", "ratio"}


def det_features(meta, sig, F4, fs, groups, seg_start, cache=None):
    if cache and os.path.exists(cache):
        return np.load(cache)
    n = len(meta); Wn = fs // 2
    nf = F4.shape[1] // 3; Fw = np.asarray(F4[:, :nf], np.float64)
    cols = lambda gi, j: [(sum(len(g) for g in groups[:gi]) + a) * 24 + j for a in range(len(groups[gi]))]
    hist = np.clip(np.arange(n)[:, None] - np.arange(H)[::-1][None, :], 0, n - 1)
    x8 = np.arange(8) - 3.5; x16 = np.arange(16) - 7.5
    pos = meta["pos"].to_numpy()
    D = []
    for gi, g in enumerate(groups):
        for q, j in QJ.items():
            v = Fw[:, cols(gi, j)].mean(1); v = np.log(np.abs(v) + 1e-8) if q in LOGQ else v
            Hv = v[hist]
            D += [(Hv[:, -8:] * x8).sum(1) / (x8 ** 2).sum(), (Hv * x16).sum(1) / (x16 ** 2).sum(), Hv[:, -4:].mean(1) - Hv[:, :12].mean(1), Hv.std(1)]
        del Hv
        L = 4 * fs; lags = np.arange(int(0.3 * fs), int(1.5 * fs))
        reg = np.full((n, 2), np.nan); stp = np.full((n, 2), np.nan)
        for (s, sg), idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
            x = np.linalg.norm(sig[(s, sg)][:, g].astype(np.float32), axis=1)
            ends = (pos[idx] + 1) * Wn
            for b, off in enumerate((0, L)):
                e = ends - off; ok = e - L >= 0
                if not ok.any():
                    continue
                ii = idx[ok]; ee = e[ok]
                for c in range(0, len(ee), 4000):
                    M = np.stack([x[k - L:k] for k in ee[c:c + 4000]]).astype(np.float64)
                    M -= M.mean(1, keepdims=True)
                    f = np.fft.rfft(M, 2 * L, axis=1); ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :L]
                    ac = ac[:, lags] / (ac[:, :1] + 1e-12)
                    reg[ii[c:c + 4000], b] = ac.max(1); stp[ii[c:c + 4000], b] = lags[ac.argmax(1)] / fs
        D += [reg[:, 0], stp[:, 0], reg[:, 0] - reg[:, 1], stp[:, 0] - stp[:, 1]]
    DET = np.nan_to_num(np.column_stack(D)).astype(np.float32)
    DET[np.arange(n) - seg_start < H - 1] = np.nan
    if cache:
        tmp = f"{cache[:-4]}_{os.getpid()}.npy"
        np.save(tmp, DET)
        try:
            os.replace(tmp, cache)
        except OSError:
            os.remove(tmp)
    return DET
