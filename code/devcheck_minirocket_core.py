import itertools
import numpy as np

KI = np.array(list(itertools.combinations(range(9), 3)))
PHI = (np.sqrt(5) + 1) / 2


def conv(Xc, d):
    p = 4 * d
    Xp = np.pad(Xc, ((0, 0), (0, 0), (p, p)))
    S = np.stack([Xp[:, :, j * d:j * d + Xc.shape[2]] for j in range(9)])
    return -S.sum(0), S


class MiniRocket:
    def __init__(self, L, nch):
        self.L, self.nch = L, nch

    def fit(self, X, rng, num_features=10000, max_dil=32):
        nf = num_features // 84; tmd = min(nf, max_dil); mult = nf / tmd
        L = self.L; me = np.log2((L - 1) / 8)
        self.dil, cnt = np.unique(np.floor(np.logspace(0, me, tmd, base=2)).astype(int), return_counts=True)
        self.fpd = (cnt * mult).astype(int); r = nf - self.fpd.sum(); i = 0
        while r > 0:
            self.fpd[i] += 1; r -= 1; i = (i + 1) % len(self.fpd)
        ncomb = 84 * len(self.dil); mc = min(self.nch, 9)
        nch = np.floor(2 ** rng.uniform(0, np.log2(mc + 1), ncomb)).astype(int).clip(1, mc)
        self.chs = [rng.choice(self.nch, c, replace=False) for c in nch]
        q = np.array([((i + 1) * PHI) % 1 for i in range(84 * self.fpd.sum())])
        self.bias, fi, ci = [], 0, 0
        for di, d in enumerate(self.dil):
            for k in range(84):
                ex = X[rng.integers(len(X))][None]
                base, S = conv(ex, d); a, b_, c_ = KI[k]; ch = self.chs[ci]
                C = (base[:, ch].sum(1) + 3 * (S[a] + S[b_] + S[c_])[:, ch].sum(1))[0]
                self.bias.append(np.quantile(C, q[fi:fi + self.fpd[di]])); fi += self.fpd[di]; ci += 1
        return self

    def transform(self, X, chunk=400):
        L = self.L; out = np.zeros((len(X), 84 * self.fpd.sum()), np.float16)
        for c0 in range(0, len(X), chunk):
            Xc = X[c0:c0 + chunk]; fi, ci = 0, 0
            for di, d in enumerate(self.dil):
                base, S = conv(Xc, d); p = 4 * d
                for k in range(84):
                    a, b_, c_ = KI[k]; ch = self.chs[ci]
                    C = base[:, ch].sum(1) + 3 * (S[a] + S[b_] + S[c_])[:, ch].sum(1)
                    if (di + k) % 2 == 1 and L > 2 * p:
                        C = C[:, p:-p]
                    bb = self.bias[ci]
                    out[c0:c0 + chunk, fi:fi + len(bb)] = (C[:, :, None] > bb[None, None, :]).mean(1)
                    fi += len(bb); ci += 1
        return out
