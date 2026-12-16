import os, sys, itertools
import numpy as np
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "devcheck_target.py")).read()
exec(_src[:_src.index("def fold_match(")])
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import roc_auc_score
NPZ = lambda tag: os.path.join(OUTD, f"{cohort}__{tag}.npz")
CH = [c for g in groups for c in g]; L = 4 * fs; KI = np.array(list(itertools.combinations(range(9), 3)))
PHI = (np.sqrt(5) + 1) / 2


def windows(idx):
    out = np.zeros((len(idx), len(CH), L), np.float32)
    pos_ = meta.pos.to_numpy(); sg_ = meta.seg.to_numpy()
    for k, w in enumerate(idx):
        e = (pos_[w] + 1) * Wn
        out[k] = sig[(subj[w], sg_[w])][e - L:e][:, CH].T
    return out


def conv(Xc, d):
    p = 4 * d
    Xp = np.pad(Xc, ((0, 0), (0, 0), (p, p)))
    S = np.stack([Xp[:, :, j * d:j * d + Xc.shape[2]] for j in range(9)])
    return -S.sum(0), S


class MiniRocket:
    def fit(self, X, rng, num_features=10000, max_dil=32):
        nf = num_features // 84; tmd = min(nf, max_dil); mult = nf / tmd
        me = np.log2((L - 1) / 8)
        self.dil, cnt = np.unique(np.floor(np.logspace(0, me, tmd, base=2)).astype(int), return_counts=True)
        self.fpd = (cnt * mult).astype(int); r = nf - self.fpd.sum(); i = 0
        while r > 0:
            self.fpd[i] += 1; r -= 1; i = (i + 1) % len(self.fpd)
        ncomb = 84 * len(self.dil); mc = min(len(CH), 9)
        nch = np.floor(2 ** rng.uniform(0, np.log2(mc + 1), ncomb)).astype(int).clip(1, mc)
        self.chs = [rng.choice(len(CH), c, replace=False) for c in nch]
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
        out = np.zeros((len(X), 84 * self.fpd.sum()), np.float16)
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


zA = np.load(NPZ("RF_as_A__A_target__k1__A_features"))
folds = list(GroupKFold(5).split(np.arange(NP), groups=np.arange(NP)))
pairs_all = np.r_[PAIRS["1-4 s"][0], PAIRS["1-4 s"][1], PAIRS["0.5 s"][0], PAIRS["0.5 s"][1]]
rs = np.random.default_rng(99); fpsamp = np.zeros(n, bool)
fpsamp[rs.choice(np.flatnonzero(elig), min(int(elig.sum()), 150000), replace=False)] = True
sc = {"ridge": np.full(n, np.nan), "rf": np.full(n, np.nan), "a_same": np.full(n, np.nan)}
for fi_, (tr_i, te_i) in enumerate(folds):
    rng = np.random.default_rng(SEED + fi_)
    trm = np.isin(P, tr_i)
    pos = np.flatnonzero(posok & trm); neg = np.flatnonzero(negok & trm)
    if len(neg) > m3.NOFOG_RATIO * len(pos):
        neg = np.sort(rng.choice(neg, m3.NOFOG_RATIO * len(pos), replace=False))
    rows = np.r_[pos, neg]; yy = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    w = np.where(yy == 1, len(yy) / (2 * len(pos)), len(yy) / (2 * len(neg)))
    Xtr = windows(rows)
    mr = MiniRocket().fit(Xtr, np.random.default_rng(SEED + fi_))
    Ftr = mr.transform(Xtr).astype(np.float32); del Xtr
    tem = np.isin(P, te_i)
    pred = np.unique(np.r_[pairs_all[tem[pairs_all]], np.flatnonzero(tem & fpsamp)])
    Fte = mr.transform(windows(pred)).astype(np.float32)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    rc = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit((Ftr - mu) / sd, yy, sample_weight=w)
    sc["ridge"][pred] = rc.decision_function((Fte - mu) / sd)
    fa = m4.mi_rank(F4[rows], yy, SEED)[:m4.K_FEATS]
    ra = RandomForestClassifier(n_estimators=m4.N_TREES, n_jobs=-1, random_state=SEED).fit(F4[rows][:, fa], yy, sample_weight=w)
    sc["a_same"][pred] = ra.predict_proba(F4[pred][:, fa])[:, 1]
    Xa = np.hstack([F4[rows], Ftr]); feats = m4.mi_rank(Xa, yy, SEED)[:m4.K_FEATS]
    rf = RandomForestClassifier(n_estimators=m4.N_TREES, n_jobs=-1, random_state=SEED).fit(Xa[:, feats], yy, sample_weight=w)
    sc["rf"][pred] = rf.predict_proba(np.hstack([F4[pred], Fte])[:, feats])[:, 1]
    log(f"fold {fi_}: features {Ftr.shape[1]}, train {len(rows)}, predicted {len(pred)}, ridge alpha {rc.alpha_}, MiniRocket features among RF top-23: {int((feats >= F4.shape[1]).sum())}")
    del Ftr, Fte, Xa
pp, nn = PAIRS["1-4 s"]
for k, tag in (("a_same", "RF_as_A__A_target__A_features__MR_rows"), ("ridge", "MiniRocketMV__ridge__A_target"), ("rf", "RF_as_A__A_target__A_features_+_MiniRocketMV")):
    s_ = sc[k]
    np.savez(NPZ(tag), **{f"pos_{k2}": s_[v[0]] for k2, v in PAIRS.items()}, **{f"neg_{k2}": s_[v[1]] for k2, v in PAIRS.items()},
             **{f"pat_{k2}": P[v[0]] for k2, v in PAIRS.items()}, sc=s_.astype(np.float32), P=P.astype(np.int16), zone_ok=zone_ok,
             elig=elig & fpsamp, un=zA["un"], t2=zA["t2"], fp_all=zA["fp_all"], fp_un=zA["fp_un"])
    log("done", tag, "AUC 1-4 s", round(roc_auc_score(np.r_[np.ones(len(pp)), np.zeros(len(nn))], np.r_[s_[pp], s_[nn]]), 3))
