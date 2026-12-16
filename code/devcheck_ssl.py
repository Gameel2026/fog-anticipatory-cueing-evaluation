import os, sys, time, subprocess
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, ROOT)
OUTS = os.path.join(ROOT, "results_devcheck", "ssl"); os.makedirs(OUTS, exist_ok=True)
FS, T, STEP = 100, 800, 400
COH = ("tdcsfog", "defog")


def to100(x, fs):
    from scipy.signal import resample_poly
    return x if fs == FS else resample_poly(x, 25, 32, axis=0)


def dump_pairs(cohort):
    sys.argv = ["x", cohort]
    src = open(os.path.join(ROOT, "devcheck_info.py")).read()
    g = {"__file__": os.path.join(ROOT, "devcheck_info.py"), "__name__": "dc"}
    exec(src[:src.index("def null_sets(")], g)
    import mx4_reeval as m4
    meta, sig, PT, LAB, PAT, HALF, F4, P = (g[k] for k in ("meta", "sig", "PT", "LAB", "PAT", "HALF", "F4", "P"))
    fs = m4.COHORTS[cohort]["fs"]; Wn = fs // 2
    DET = np.nan_to_num(np.load(os.path.join(m4.OUT, cohort, "checkpoints", "features_DET.npy"), mmap_mode="r")[PT].astype(np.float64))
    subj, seg, pos = meta.subject.to_numpy(), meta.seg.to_numpy(), meta.pos.to_numpy()
    X8, X4 = [], []
    for w in PT:
        e = (pos[w] + 1) * Wn; x = sig[(subj[w], seg[w])]
        a = x[max(0, e - 8 * fs):e].astype(np.float64)
        if len(a) < 8 * fs:
            a = np.vstack([np.zeros((8 * fs - len(a), 3)), a])
        X8.append(to100(a, fs)[-T:].T); X4.append(a[-4 * fs:].T)
    half_of = {int(s): int(h) for s, h in zip(subj[PT], HALF)}
    np.savez(os.path.join(OUTS, f"pairs_{cohort}.npz"), X8=np.array(X8, np.float32), X4=np.array(X4, np.float32), A=np.asarray(F4[PT], np.float64),
             DET=DET, LAB=LAB, PAT=PAT, HALF=HALF, SUBJ=subj[PT], fs=fs, half_s=np.array(list(half_of.items())))
    print(cohort, "pairs", int(LAB.sum()), "patients", len(np.unique(PAT)), "8 s windows shorter than 8 s:", int(sum(((pos[w] + 1) * Wn) < 8 * fs for w in PT)))


def build_pool():
    import mx4_reeval as m4
    from fog_pipeline import Config, bandpass
    out = {}
    for c in COH:
        W, S = [], []
        for r in m4.COHORTS[c]["load"]():
            x = to100(bandpass(r["x"], Config(fs=r["fs"], causal_filter=True)), r["fs"]).astype(np.float32)
            st = np.arange(0, len(x) - T + 1, STEP)
            if len(st):
                W.append(np.stack([x[s:s + T].T for s in st])); S.append(np.full(len(st), r["subject"]))
        out[c] = (np.concatenate(W), np.concatenate(S)); print(c, "pool windows", len(out[c][0]), f"({len(out[c][0]) * STEP / FS / 3600:.1f} h)", flush=True)
    np.savez(os.path.join(OUTS, "pool.npz"), **{f"W_{c}": out[c][0] for c in COH}, **{f"S_{c}": out[c][1] for c in COH})


def encoder():
    import torch.nn as nn
    L = []; ci = 3
    for co in (32, 64, 128, 128):
        L += [nn.Conv1d(ci, co, 7, 2, 3), nn.BatchNorm1d(co), nn.GELU()]; ci = co
    return nn.Sequential(*L, nn.AdaptiveAvgPool1d(1), nn.Flatten())


def augment(x, g):
    import torch, torch.nn.functional as F
    B = x.shape[0]; dev = x.device
    L = int(0.75 * T); st = torch.randint(0, T - L + 1, (B,), generator=g, device="cpu")
    idx = (st[:, None] + torch.arange(L)[None]).to(dev)
    v = torch.gather(x, 2, idx[:, None, :].expand(-1, 3, -1)); v = F.interpolate(v, size=T, mode="linear", align_corners=False)
    v = v * (0.8 + 0.4 * torch.rand(B, 1, 1, generator=g).to(dev))
    ax = torch.randn(B, 3, generator=g).to(dev); ax = ax / ax.norm(dim=1, keepdim=True)
    ang = (torch.rand(B, generator=g).to(dev) * 2 - 1) * np.pi / 12
    K = torch.zeros(B, 3, 3, device=dev); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]; K = K - K.transpose(1, 2)
    R = torch.eye(3, device=dev)[None] + torch.sin(ang)[:, None, None] * K + (1 - torch.cos(ang))[:, None, None] * (K @ K)
    v = R @ v
    return v + 0.05 * torch.randn(v.shape, generator=g).to(dev)


def pretrain(k, epochs=20, bs=256, max_batches=None):
    import torch, torch.nn as nn, torch.nn.functional as F
    Z = np.load(os.path.join(OUTS, "pool.npz")); halves = {c: dict(np.load(os.path.join(OUTS, f"pairs_{c}.npz"))["half_s"].tolist()) for c in COH}
    W, keep = [], []
    for c in COH:
        w, s = Z[f"W_{c}"], Z[f"S_{c}"]; m = np.array([halves[c].get(int(x), -1) != k for x in s])
        W.append(w[m]); keep.append(f"{c}: {m.sum()} of {len(m)} windows")
    W = np.concatenate(W); sd = W.std(axis=(0, 2), keepdims=True) + 1e-6
    torch.manual_seed(k); g = torch.Generator().manual_seed(100 + k); dev = "cuda"
    enc = encoder().to(dev); head = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64)).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3)
    Xg = torch.from_numpy(W / sd).float(); t0 = time.time(); hist = []
    for ep in range(epochs):
        perm = torch.randperm(len(Xg), generator=g); tot = 0.0; nb = 0
        for b in range(0, len(Xg) - bs + 1, bs):
            x = Xg[perm[b:b + bs]].to(dev, non_blocking=True)
            z = F.normalize(head(enc(torch.cat([augment(x, g), augment(x, g)]))), dim=1)
            s = z @ z.T / 0.1; s.fill_diagonal_(-1e9); n = len(x)
            tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(dev)
            loss = F.cross_entropy(s, tgt); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
            if max_batches and nb >= max_batches:
                break
        hist.append(tot / nb); print(f"encoder {k} epoch {ep + 1}: loss {tot / nb:.3f}, {time.time() - t0:.0f} s", flush=True)
        if max_batches:
            break
    torch.save({"enc": enc.state_dict(), "sd": sd, "loss": hist, "seconds": time.time() - t0, "windows": keep}, os.path.join(OUTS, f"encoder_{k}.pt"))


def embed(X, k, random=False):
    import torch
    enc = encoder(); ck = torch.load(os.path.join(OUTS, f"encoder_{k}.pt"))
    if random:
        torch.manual_seed(1000 + k); enc = encoder()
    else:
        enc.load_state_dict(ck["enc"])
    enc.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(X), 512):
            out.append(enc(torch.from_numpy(X[b:b + 512] / ck["sd"]).float()).numpy())
    return np.concatenate(out)


def evaluate():
    from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    import devcheck_minirocket_core as MR
    rows = []
    for c in COH:
        D = np.load(os.path.join(OUTS, f"pairs_{c}.npz")); y, H, PAT = D["LAB"].astype(int), D["HALF"], D["PAT"]
        sc = {k: np.zeros(len(y)) for k in ("SSL probe", "random encoder probe", "RF A + DET", "MiniRocket + ridge", "RF A + DET + SSL")}
        for h in (0, 1):
            te, tr = H == h, H != h
            E, Er = embed(D["X8"], h), embed(D["X8"], h, random=True)
            lp = lambda Z: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            sc["SSL probe"][te] = lp(E); sc["random encoder probe"][te] = lp(Er)
            AD = np.hstack([D["A"], D["DET"]])
            rf = lambda Z: RandomForestClassifier(300, min_samples_leaf=5, n_jobs=3, random_state=42).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            sc["RF A + DET"][te] = rf(AD); sc["RF A + DET + SSL"][te] = rf(np.hstack([AD, E]))
            mr = MR.MiniRocket(D["X4"].shape[2], 3).fit(D["X4"][tr], np.random.default_rng(42 + h))
            Ftr, Fte = mr.transform(D["X4"][tr]).astype(np.float32), mr.transform(D["X4"][te]).astype(np.float32)
            rc = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))).fit(Ftr, y[tr]); sc["MiniRocket + ridge"][te] = rc.decision_function(Fte)
        auc = {k: roc_auc_score(y, v) for k, v in sc.items()}
        rng = np.random.default_rng(7); pats = np.unique(PAT); idx = {p: np.flatnonzero(PAT == p) for p in pats}
        best = max(("RF A + DET", "MiniRocket + ridge"), key=lambda k: auc[k])
        B = {"SSL - best existing": [], "SSL - random encoder": []}
        for _ in range(1000):
            ii = np.concatenate([idx[p] for p in rng.choice(pats, len(pats))])
            if y[ii].min() == y[ii].max():
                continue
            a = roc_auc_score(y[ii], sc["SSL probe"][ii])
            B["SSL - best existing"].append(a - roc_auc_score(y[ii], sc[best][ii])); B["SSL - random encoder"].append(a - roc_auc_score(y[ii], sc["random encoder probe"][ii]))
        for k, v in auc.items():
            rows.append({"cohort": c, "quantity": f"pair AUC, {k}", "estimate": v, "lo": np.nan, "hi": np.nan})
        for k, v in B.items():
            est = auc["SSL probe"] - (auc[best] if "best" in k else auc["random encoder probe"])
            rows.append({"cohort": c, "quantity": k + (f" ({best})" if "best" in k else ""), "estimate": est, "lo": np.quantile(v, 0.025), "hi": np.quantile(v, 0.975)})
        rows.append({"cohort": c, "quantity": "pairs", "estimate": int(y.sum()), "lo": len(pats), "hi": np.nan})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTS, "ssl_probe_results.csv"), index=False)
    pd.set_option("display.width", 200); print(R.round(4).to_string(index=False))
    g = {c: R[R.cohort == c].set_index("quantity") for c in COH}
    d = {c: g[c][g[c].index.str.startswith("SSL - best")].iloc[0] for c in COH}; r = {c: g[c].loc["SSL - random encoder"] for c in COH}
    ok = [c for c in COH if d[c].estimate >= 0.03 and d[c].lo > 0 and r[c].lo > 0 and d[[o for o in COH if o != c][0]].estimate >= -0.01]
    print("GO" if ok else "NO-GO", ok)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "pairs":
        dump_pairs(sys.argv[2])
    elif a == "pool":
        build_pool()
    elif a == "speed":
        pretrain(0, epochs=1, max_batches=50)
    elif a == "pretrain":
        pretrain(int(sys.argv[2]))
    elif a == "eval":
        evaluate()
    elif a == "all":
        for c in COH:
            subprocess.run([sys.executable, "-W", "ignore", __file__, "pairs", c], check=True)
        subprocess.run([sys.executable, "-W", "ignore", __file__, "pool"], check=True)
