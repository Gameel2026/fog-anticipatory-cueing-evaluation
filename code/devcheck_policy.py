import os, time, ctypes, pickle
from devcheck_ctl import ARGS, np, m3, m4, mx5, mb, Parallel, delayed, HD, H_, OUTC, FKEYS, cohort_meta, full_ev, fold_scores, have, save_cues, term_table, timely_merged
import llvmlite.binding as llvm
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

PO = "Event-level policy"
BKEYS = ("primary", "T2-3", "T2+3")
NX = 8
LMIN = mb.GAP_W
GENS, POP, RESTARTS = int(os.environ.get("GENS", "150")), 16, int(os.environ.get("RESTARTS", "1"))
IR = r"""
define void @sim(i64 %n, double* %s, double* %v, i8* %first, i64* %zc, double %ton, double %toff, i64 %M, i64 %L, i64* %st, i64* %res) {
entry:
  br label %head
head:
  %i = phi i64 [0, %entry], [%i1, %next]
  %start = phi i64 [-1, %entry], [%startN, %next]
  %lock = phi i64 [0, %entry], [%lockN, %next]
  %on = phi i64 [0, %entry], [%onN, %next]
  %fd = phi i64 [0, %entry], [%fdN, %next]
  %runs = phi i64 [0, %entry], [%runsN, %next]
  %c = icmp slt i64 %i, %n
  br i1 %c, label %body, label %exit
body:
  %fp = getelementptr i8, i8* %first, i64 %i
  %f8 = load i8, i8* %fp
  %isf = icmp ne i8 %f8, 0
  %ison = icmp sge i64 %start, 0
  %vp = getelementptr double, double* %v, i64 %i
  %vv = load double, double* %vp
  %low = fcmp olt double %vv, %toff
  %len = sub i64 %i, %start
  %cap = icmp sge i64 %len, %M
  %e1 = or i1 %low, %cap
  %e2 = or i1 %e1, %isf
  %close = and i1 %ison, %e2
  %lock0 = select i1 %isf, i64 0, i64 %lock
  %closeL = select i1 %isf, i64 0, i64 %L
  %lock1 = select i1 %close, i64 %closeL, i64 %lock0
  %s1 = select i1 %close, i64 -1, i64 %start
  br i1 %close, label %doclose, label %after
doclose:
  %za = getelementptr i64, i64* %zc, i64 %i
  %zb = getelementptr i64, i64* %zc, i64 %start
  %zav = load i64, i64* %za
  %zbv = load i64, i64* %zb
  %zeq = icmp eq i64 %zav, %zbv
  %inc = zext i1 %zeq to i64
  %fdc = add i64 %fd, %inc
  br label %after
after:
  %fdN = phi i64 [%fd, %body], [%fdc, %doclose]
  %offn = icmp slt i64 %s1, 0
  %free = icmp eq i64 %lock1, 0
  %sp = getelementptr double, double* %s, i64 %i
  %sv = load double, double* %sp
  %hi = fcmp oge double %sv, %ton
  %g1 = and i1 %offn, %free
  %go = and i1 %g1, %hi
  %startN = select i1 %go, i64 %i, i64 %s1
  %dec = sub i64 %lock1, 1
  %lock2 = select i1 %free, i64 0, i64 %dec
  %lockN = select i1 %offn, i64 %lock2, i64 0
  %onnow = icmp sge i64 %startN, 0
  %onz = zext i1 %onnow to i64
  %onN = add i64 %on, %onz
  %gz = zext i1 %go to i64
  %runsN = add i64 %runs, %gz
  %op = getelementptr i64, i64* %st, i64 %i
  store i64 %startN, i64* %op
  br label %next
next:
  %i1 = add i64 %i, 1
  br label %head
exit:
  %open = icmp sge i64 %start, 0
  br i1 %open, label %last, label %done
last:
  %zla = getelementptr i64, i64* %zc, i64 %n
  %zlb = getelementptr i64, i64* %zc, i64 %start
  %zlav = load i64, i64* %zla
  %zlbv = load i64, i64* %zlb
  %zleq = icmp eq i64 %zlav, %zlbv
  %linc = zext i1 %zleq to i64
  %fdl = add i64 %fd, %linc
  br label %done
done:
  %fdE = phi i64 [%fd, %exit], [%fdl, %last]
  store i64 %on, i64* %res
  %r1 = getelementptr i64, i64* %res, i64 1
  store i64 %fdE, i64* %r1
  %r2 = getelementptr i64, i64* %res, i64 2
  store i64 %runs, i64* %r2
  ret void
}
"""
_F = {}


def simfn():
    if "f" not in _F:
        llvm.initialize(); llvm.initialize_native_target(); llvm.initialize_native_asmprinter()
        mod = llvm.parse_assembly(IR); mod.verify()
        tm = llvm.Target.from_default_triple().create_target_machine(opt=2)
        eng = llvm.create_mcjit_compiler(mod, tm); eng.finalize_object()
        p = ctypes.c_void_p
        _F["eng"], _F["mod"] = eng, mod
        _F["f"] = ctypes.CFUNCTYPE(None, ctypes.c_int64, p, p, p, p, ctypes.c_double, ctypes.c_double, ctypes.c_int64, ctypes.c_int64, p, p)(eng.get_function_address("sim"))
    return _F["f"]


class Sim:
    def __init__(self, ev, X):
        self.ev, self.n = ev, ev.n
        self.X = np.ascontiguousarray(X, np.float64)
        self.first = np.ascontiguousarray(ev.first.astype(np.uint8))
        self.zc = np.ascontiguousarray(np.r_[0, np.cumsum(ev.zone)].astype(np.int64))
        self.st = np.empty(self.n, np.int64); self.res = np.zeros(3, np.int64)
        self.k = ev.has_pre & (ev.es > 0)
        self.hours = self.n * 0.5 / 3600
        self.last = None

    def run(self, s, v, ton, toff, M, L):
        simfn()(self.n, s.ctypes.data, v.ctypes.data, self.first.ctypes.data, self.zc.ctypes.data, ton, toff, int(M), int(L), self.st.ctypes.data, self.res.ctypes.data)
        return self.res[0] / self.n

    def timely(self):
        ev = self.ev; es = ev.es[self.k]; s0 = self.st[es - 1]; lead = es - s0
        return int(((s0 >= 0) & (lead >= 2) & (lead <= m3.PRE_W) & (s0 >= ev.pe[self.k])).sum())


def decode(p):
    w = p[:NX] / (np.linalg.norm(p[:NX]) + 1e-12); v = p[NX:2 * NX] / (np.linalg.norm(p[NX:2 * NX]) + 1e-12)
    M = int(np.clip(np.round(2 ** (3 + 2 * p[2 * NX])), 4, 4096))
    L = int(np.clip(np.round(LMIN * 2 ** p[2 * NX + 1]), LMIN, 64))
    return w, v, M, L, float(p[2 * NX + 2])


def fit_theta(sim, p, target, it=14, warm=True):
    w, v, M, L, g = decode(p)
    S = sim.X @ np.column_stack([w, v])
    s, c = np.ascontiguousarray(S[:, 0]), np.ascontiguousarray(S[:, 1])
    best, lo, hi = None, -8.0, 16.0
    x, step = (sim.last, 0.05) if warm and sim.last is not None else (None, None)
    for _ in range(it + 8):
        mid = (lo + hi) / 2 if x is None else x
        on = sim.run(s, c, mid, mid - g, M, L)
        if best is None or abs(on - target) < best[0]:
            best = (abs(on - target), mid)
        if best[0] < 0.005 * target or hi - lo < 1e-6:
            break
        if on > target:
            lo = mid
        else:
            hi = mid
        if x is not None:
            x = mid + step if on > target else mid - step
            step *= 2
            x = None if (lo > -8 and hi < 16) or not lo < x < hi else x
    if mid != best[1]:
        on = sim.run(s, c, best[1], best[1] - g, M, L)
    sim.last = best[1]
    return best[1], on


def value(sim, p, target, budget):
    _, on = fit_theta(sim, p, target)
    miss = max(0.0, abs(on - target) / target - 0.02)
    val = 100 * sim.timely() / max(len(sim.ev.es), 1) - 500 * miss
    if budget is not None:
        val -= 50 * max(0.0, sim.res[1] / sim.hours / budget - 1)
    return val


def starts():
    out = []
    for w in ((0, 1, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0, 0, 0), (0, 1, 0, 0, 1, 0, 0, 0), (1, 0, 0, 1, 0, 0, 0, 0)):
        for m in (1.0, 4.0):
            for g in (0.1, 0.6):
                out.append(np.r_[w, w, m, 0.0, g].astype(float))
    return out


def cma(f, x0, sigma, gens, pop, rng):
    n = len(x0); mu = pop // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); me = 1 / (w ** 2).sum()
    cc, cs = (4 + me / n) / (n + 4 + 2 * me / n), (me + 2) / (n + me + 5)
    c1 = 2 / ((n + 1.3) ** 2 + me); cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
    ds = 1 + 2 * max(0, np.sqrt((me - 1) / (n + 1)) - 1) + cs
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
    m = x0.copy(); C = np.eye(n); pc = np.zeros(n); ps = np.zeros(n)
    for g in range(gens):
        d, B = np.linalg.eigh(C); d = np.sqrt(np.maximum(d, 1e-12))
        Z = rng.standard_normal((pop, n)); Y = (Z * d) @ B.T
        fit = np.array([f(m + sigma * y) for y in Y])
        o = np.argsort(-fit, kind="stable")[:mu]; yw = w @ Y[o]
        m = m + sigma * yw
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (B @ ((B.T @ yw) / d))
        hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) < (1.4 + 2 / (n + 1)) * chi
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * me) * yw
        C = (1 - c1 - cm) * C + c1 * np.outer(pc, pc) + cm * (Y[o].T * w) @ Y[o]
        C = (C + C.T) / 2
        sigma = min(sigma * np.exp((cs / ds) * (np.linalg.norm(ps) / chi - 1)), 1.0)
    return m


def learn(sim, target, budget, seed, gens=None, restarts=None):
    f = lambda p: value(sim, p, target, budget)
    S = starts(); v0 = np.array([f(p) for p in S]); order = np.argsort(-v0, kind="stable")
    best = (v0[order[0]], S[order[0]])
    for r in range(restarts or RESTARTS):
        m = cma(f, S[order[r]], 0.3, gens or GENS, POP, np.random.default_rng([seed, r]))
        best = max(best, (f(m), m), key=lambda t: t[0])
    th, on = fit_theta(sim, best[1], target)
    return best[1], th, {"train_value": best[0], "train_start_value": float(v0.max()), "train_cue_on": on, "train_fd": sim.res[1] / sim.hours}


def play(sim, p, th):
    w, v, M, L, g = decode(p)
    sim.run(sim.X @ w, sim.X @ v, th, th - g, M, L)
    return sim.st >= 0


def nscore(ref, x):
    r = np.sort(np.asarray(ref, float)); n = len(r); x = np.asarray(x, float)
    return norm.ppf((0.5 * (np.searchsorted(r, x, "left") + np.searchsorted(r, x, "right")) + 0.5) / (n + 1))


def inputs(ev, zh, zd, zt):
    h, d = {k: mb.smooth(ev, zh, k) for k in (1, 4, 8)}, {k: mb.smooth(ev, zd, k) for k in (1, 4, 8)}
    return np.column_stack([h[1], h[4], h[1] - h[8], d[1], d[4], d[1] - d[8], np.maximum(h[4], d[4]), mb.smooth(ev, zt, 4)])


def det_scores(DET, y, ok, groups, tr, te, seed):
    def fp(rows, pred):
        m, s = DET[rows].mean(0), DET[rows].std(0) + 1e-6
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300).fit(np.clip((DET[rows] - m) / s, -5, 5), y[rows])
        return clf.decision_function(np.clip((DET[pred] - m) / s, -5, 5))
    rng = np.random.default_rng(seed)
    def sub(rows):
        n0, n1 = rows[y[rows] == 0], rows[y[rows] == 1]
        return np.sort(np.r_[n1, rng.choice(n0, min(len(n0), 10 * len(n1)), replace=False)])
    pats = np.unique(groups[tr]); oof = np.full(len(y), np.nan)
    for a, b in GroupKFold(3).split(pats, groups=pats):
        oof[np.flatnonzero(np.isin(groups, pats[b]))] = fp(sub(np.flatnonzero(np.isin(groups, pats[a]) & ok)), np.flatnonzero(np.isin(groups, pats[b])))
    return oof[tr], fp(sub(tr[ok[tr]]), te)


def prep(c, seed):
    meta = cohort_meta(c); y2 = meta["y2"].to_numpy(); y4 = m3.relabel(meta, y2)
    DET = np.load(os.path.join(m3.CK if c == "twente" else os.path.join(m4.OUT, c, "checkpoints"), "features_DET.npy")).astype(np.float64)
    pos = meta["pos"].to_numpy()
    ok = (pos >= 15) & (y4 != 2) & np.isfinite(DET).all(1)
    return meta, y2, (y4 == 1).astype(int), ok, np.nan_to_num(DET)


def fold_inputs(c, seed, s, meta, y2, y, ok, DET):
    f = fold_scores(c, seed, s); tr, te = f["tr"], f["te"]
    et, ee = m3.Ev(meta, y2, tr), m3.Ev(meta, y2, te)
    t_tr, t_te = det_scores(DET, y, ok, meta["subject"].to_numpy(), tr, te, seed)
    Z = {k: (nscore(a, a), nscore(a, b)) for k, (a, b) in (("h", f[H_]), ("d", f[HD]), ("t", (t_tr, t_te)))}
    return f, et, ee, inputs(et, Z["h"][0], Z["d"][0], Z["t"][0]), inputs(ee, Z["h"][1], Z["d"][1], Z["t"][1])


def selftest(c, seed=42):
    meta, y2, y, ok, DET = prep(c, seed); s = np.unique(meta["subject"])[0]
    f, et, ee, Xt, Xe = fold_inputs(c, seed, s, meta, y2, y, ok, DET)
    sim = Sim(et, Xt); rng = np.random.default_rng(1)
    for i in range(12):
        p = starts()[i % 16] + 0.4 * rng.standard_normal(2 * NX + 3)
        th, on = fit_theta(sim, p, 0.3); cue = play(sim, p, th); lc = mb.light_counts(et, cue)
        assert abs(cue.mean() - on) < 1e-12 and sim.timely() == lc["timely_lead1"].sum() == timely_merged(et, cue).sum() and sim.res[1] == lc["fd"].sum(), (i, sim.timely(), lc["timely_lead1"].sum(), timely_merged(et, cue).sum(), sim.res[1], lc["fd"].sum())
    t0 = time.time(); [value(sim, p, 0.3, 50.0) for p in starts()]
    print(c, "simulator equals light_counts on 12 random policies; windows", et.n, "ms per evaluation", round(1000 * (time.time() - t0) / 16, 1), flush=True)


def run(c, seed, jobs):
    meta, y2, y, ok, DET = prep(c, seed); ev = full_ev(meta); subs = np.unique(meta["subject"])
    if not have(c, seed, subs):
        print(c, seed, "inputs missing; skipped", flush=True)
        return
    d = os.path.join(OUTC, c, f"seed{seed}", "policy"); os.makedirs(d, exist_ok=True)

    def one(s):
        fn = os.path.join(d, f"{s}.pkl")
        if os.path.exists(fn):
            return pickle.load(open(fn, "rb"))
        t0 = time.time()
        f, et, ee, Xt, Xe = fold_inputs(c, seed, s, meta, y2, y, ok, DET)
        st, se, b = Sim(et, Xt), Sim(ee, Xe), f["b"]; cues, info = {}, []
        jobsl = [("burden", k, b["targets"][k], None) for k in BKEYS] + [("frontier", k, b["target"], m * b["fa_budget"]) for m, k in zip(mx5.FA_MULT, FKEYS)]
        for i, (v, k, t, fa) in enumerate(jobsl):
            p, th, r = learn(st, t, fa, seed * 100 + i)
            cues[(v, k)] = play(se, p, th)
            info.append(dict(r, subject=s, variant=v, key=k, target=t, budget=fa, theta=th, params=p))
        out = (s, f["te"], cues, info, b["target"], Xe)
        pickle.dump(out, open(fn, "wb"), protocol=4)
        print(time.strftime("%H:%M:%S"), c, seed, "patient", s, f"{time.time() - t0:.0f} s", flush=True)
        return out
    R = Parallel(n_jobs=jobs)(delayed(one)(s) for s in subs)
    cues = {k: np.zeros(ev.n, bool) for k in R[0][2]}
    for _, te, o, _, _, _ in R:
        for k in cues:
            cues[k][te] = o[k]
    save_cues(c, seed, PO, cues)
    T = term_table(ev, cues, PO); T["c_star"] = sum(r[4] * len(r[1]) for r in R) / ev.n
    T.to_csv(os.path.join(OUTC, c, f"seed{seed}", "terms_policy.csv"), index=False)
    print(time.strftime("%H:%M:%S"), c, seed, "policy done", flush=True)


if __name__ == "__main__":
    if ARGS[0] == "selftest":
        selftest(ARGS[1])
    else:
        for sd in (int(x) for x in ARGS[1].split(",")):
            run(ARGS[0], sd, int(os.environ.get("JOBS", "8")))
