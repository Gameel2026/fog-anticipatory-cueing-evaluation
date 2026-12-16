import os, time, pickle
from devcheck_ctl import ARGS, np, pd, m3, mx5, mb, Parallel, delayed, HD, H_, OUTC, FKEYS, cohort_meta, full_ev, fold_scores, have, save_cues, load_cues, term_table
from devcheck_hybrid import fuse

SEL, FUS, SUS, HOLD = "Selected hybrid", "Fusion (mean or max)", "Start-sustain", "H with off-delay"
RULES = {SEL: ("mean", "max", "sustain"), FUS: ("mean", "max"), SUS: ("sustain",), HOLD: ("hold",)}


class View:
    def __init__(self, ev):
        self.ev, self.n, self.first = ev, ev.n, ev.first

    def cue(self, s, on, off, keep=None):
        lo = s < off if keep is None else (s < off) & ~keep
        lab = np.where(s >= on, 1, np.where(lo, 0, -1)); lab[self.first & (lab == -1)] = 0
        i = np.maximum.accumulate(np.where(lab >= 0, np.arange(self.n), 0))
        return lab[i] == 1

    def seg_end(self):
        if not hasattr(self, "_se"):
            self._se = self.ev.seg_start + self.ev.seg_len
        return self._se

    def frac(self, N, on, off, m=None):
        pos, s, fi, kp = N; a = s >= on; z = a | fi
        z |= (s < off) if kp is None else (s < off) & ~kp
        e = np.flatnonzero(z); p = pos[e]; q = a[e]; end = np.r_[p[1:], self.n][q]; st = p[q]; t = (end - st).sum()
        if m is not None and len(st):
            t += np.minimum(m, np.minimum(np.r_[st[1:], self.n], self.seg_end()[end - 1]) - end).sum()
        return float(t / self.n)

    def reduce(self, N, lo, hi, g):
        pos, s, fi, kp = N; k = np.zeros(len(s), bool) if kp is None else kp
        one = s >= hi; zero = (s < max(lo - g, 0.0)) & ~k; mid = (s < lo) & ((s >= max(hi - g, 0.0)) | k); zero |= mid & fi; keep = ~mid | fi
        i = np.flatnonzero(keep); c = np.where(one[i], 1, np.where(zero[i], 0, 2)); i = i[np.r_[True, (c[1:] == 2) | (c[1:] != c[:-1])]]
        return pos[i], s[i], fi[i], None if kp is None else kp[i]

    def delay(self, cue, m):
        last = np.maximum.accumulate(np.where(cue, np.arange(self.n), -10 ** 9))
        return (np.arange(self.n) - last <= m) & (last >= self.ev.seg_start)


def cands(v, S, targets, name, keep=None, m=None):
    out = {k: [] for k, _, _ in targets}
    for k, s in S.items():
        vals = np.r_[np.unique(s), np.inf]
        for g in mb.HGAPS:
            full = (np.arange(v.n), s, v.first, keep); node = {}; ev = lambda N, q: v.frac(N, vals[q], max(vals[q] - g, 0.0), m)
            for tk, target, fa in targets:
                lo, hi, N = 0, len(vals) - 1, full
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if (lo, hi) not in node:
                        N = N if (lo, hi) == (0, len(vals) - 1) else v.reduce(N, vals[lo], vals[hi], g); node[(lo, hi)] = (N, ev(N, mid))
                    N, f = node[(lo, hi)]; lo, hi = (mid, hi) if f > target else (lo, mid)
                th = float(vals[min((abs(ev(N, q) - target), j, q) for j, q in enumerate((lo, hi)))[2]]); cue = v.cue(s, th, max(th - g, 0.0), keep)
                if m is not None:
                    cue = v.delay(cue, m)
                on = float(cue.mean())
                out[tk].append({"set": name, "smooth": k, "theta_on": th, "gap": g, "oof_cue_on": on, "dist": abs(on - target),
                                "oof_timely_lead1_%": float(m3.fast_metrics(v.ev, cue, m3.SELECT_MERGED)["timely_lead1_%"]), "oof_false_deliveries_per_h": mb.fa_rate(v.ev, cue) if fa else np.nan})
    return out


def fold(c, seed, s, meta, u):
    f = fold_scores(c, seed, s); y2 = meta["y2"].to_numpy(); b = f["b"]; tr, te = f["tr"], f["te"]
    assert not np.isin(te, tr).any()
    et, ee = m3.Ev(meta, y2, tr), m3.Ev(meta, y2, te); vt, ve = View(et), View(ee); fu = fuse(f)
    pre = lambda x: {"tr": mb.prepare(et, x[0], u[tr]), "te": mb.prepare(ee, x[1], u[te])}
    S = {"mean": pre(fu["mean"]), "max": pre(fu["max"]), "h": pre(f[H_]), "d": pre(f[HD])}
    M = int(round(float(np.median(et.ee - et.es)))); out, pts = {n: {} for n in (*RULES, HD, H_)}, []

    def hold(p, side):
        x = S["d"][side][p["smooth"]]; return x >= max(p["theta_on"] - p["gap"], 0.0)

    def cue(p, pd_):
        if p["set"] == "d":
            return ve.cue(S["d"]["te"][p["smooth"]], p["theta_on"], max(p["theta_on"] - p["gap"], 0.0))
        x = S[p["set"] if p["set"] in S else "h"]["te"][p["smooth"]]; q = ve.cue(x, p["theta_on"], max(p["theta_on"] - p["gap"], 0.0), hold(pd_, "te") if p["set"] == "sustain" else None)
        return ve.delay(q, M) if p["set"] == "hold" else q
    tg = [(k, t, k == "primary") for k, t in b["targets"].items()]; A = {n: cands(vt, S[n]["tr"], tg, n) for n in ("mean", "max", "h", "d")}; A["hold"] = cands(vt, S["h"]["tr"], tg, "hold", m=M)
    for k, t, fa in tg:
        C, memo = {n: A[n][k] for n in A}, {}
        for key, bud in [(("burden", k), None)] + ([(("frontier", q), m * b["fa_budget"]) for m, q in zip(mx5.FA_MULT, FKEYS)] if fa else []):
            pD = mb.select(C["d"], t, bud); w = (pD["smooth"], pD["theta_on"], pD["gap"])
            if w not in memo:
                memo[w] = cands(vt, S["h"]["tr"], [(k, t, fa)], "sustain", keep=hold(pD, "tr"))[k]
            X = dict(C, sustain=memo[w])
            for n, sets in {**RULES, HD: ("d",), H_: ("h",)}.items():
                p = mb.select([x for q in sets for x in X[q]], t, bud); out[n][key] = cue(p, pD); pts.append({"controller": n, "subject": s, "variant": key[0], "key": key[1], "rule": p["set"], "smooth": p["smooth"], "gap": p["gap"], "theta_on": p["theta_on"], "oof_cue_on": p["oof_cue_on"], "oof_timely": p["oof_timely_lead1_%"], "oof_fd": p["oof_false_deliveries_per_h"], "off_delay": M})
    return s, te, out, b["target"], pts


def run(c, seed, jobs):
    t0 = time.time(); meta = cohort_meta(c); ev = full_ev(meta); subs = np.unique(meta["subject"]); d = os.path.join(OUTC, c, f"seed{seed}"); ck = os.path.join(d, "hybrid2"); os.makedirs(ck, exist_ok=True)
    assert have(c, seed, subs), (c, seed, "inputs missing")
    u = np.random.default_rng(20261210).random(len(meta))

    def one(s):
        p = os.path.join(ck, f"{s}.pkl")
        if not os.path.exists(p):
            r = fold(c, seed, s, meta, u); pickle.dump((r[0], r[1], {n: {k: np.packbits(v) for k, v in q.items()} for n, q in r[2].items()}, r[3], r[4]), open(p, "wb"), protocol=4)
        return pickle.load(open(p, "rb"))
    R = Parallel(n_jobs=jobs)(delayed(one)(s) for s in subs); T = []
    for n in (*RULES, HD, H_):
        cues = {k: np.zeros(ev.n, bool) for k in R[0][2][n]}
        for _, te, o, _, _ in R:
            for k in cues:
                cues[k][te] = np.unpackbits(o[n][k], count=len(te)).astype(bool)
        if n in (HD, H_):
            old = load_cues(c, seed, n); assert all(np.array_equal(old[k], cues[k]) for k in cues), (c, seed, n, "differs from the saved cues")
            continue
        save_cues(c, seed, n, cues); T.append(term_table(ev, cues, n))
    T = pd.concat(T, ignore_index=True); T["c_star"] = sum(t * len(te) for _, te, _, t, _ in R) / ev.n
    T.to_csv(os.path.join(d, "terms_hybrid2.csv"), index=False); pd.DataFrame(sum((r[4] for r in R), [])).to_csv(os.path.join(d, "hybrid2_choices.csv"), index=False)
    print(time.strftime("%H:%M:%S"), c, seed, f"done, {time.time() - t0:.0f} s; H and HGB-D cues equal the saved ones", flush=True)


def selftest(c):
    meta = cohort_meta(c); u = np.random.default_rng(20261210).random(len(meta)); s = np.unique(meta["subject"])[0]; t0 = time.time()
    f = fold_scores(c, 42, s); y2 = meta["y2"].to_numpy(); et = m3.Ev(meta, y2, f["tr"]); v = View(et); S = mb.prepare(et, f[H_][0], u[f["tr"]]); t = f["b"]["targets"]["primary"]
    a, b = mb.candidates(et, S, t, True), cands(v, S, [(0, t, True)], "h")[0]; print("candidates equal mx_burden:", all(x[k] == y[k] for x, y in zip(a, b) for k in x))
    no = cands(v, S, [(0, t, True)], "sustain", keep=np.zeros(et.n, bool))[0]; print("start-sustain without hold equals H:", all(x["theta_on"] == y["theta_on"] and x["oof_cue_on"] == y["oof_cue_on"] for x, y in zip(a, no)))
    keep = mb.prepare(et, f[HD][0], u[f["tr"]])[2] >= 0.5; p = cands(v, {2: S[2]}, [(0, t, False)], "sustain", keep=keep)[0][1]; q = v.cue(S[2], p["theta_on"], max(p["theta_on"] - p["gap"], 0.0), keep)
    st = q & ~(np.r_[False, q[:-1]] & ~et.first); print("every start has H above its on threshold:", bool((S[2][st] >= p["theta_on"]).all()), int(st.sum())); off = max(p["theta_on"] - p["gap"], 0.0); x = np.zeros(et.n, bool); o = False
    for i in range(et.n):
        o = S[2][i] >= p["theta_on"] or ((o and not et.first[i]) and (S[2][i] >= off or keep[i])); x[i] = o
    print("state machine written as a loop gives the same cue:", np.array_equal(x, q)); m = 5; d = v.delay(q, m); y = np.zeros(et.n, bool); left = 0
    for i in range(et.n):
        left = 0 if et.first[i] else left
        if q[i]:
            y[i], left = True, m
        elif left:
            y[i], left = True, left - 1
    print("off-delay loop gives the same cue:", np.array_equal(y, d)); print("setup", round(time.time() - t0), "s"); t0 = time.time()
    r = fold(c, 42, s, meta, u); old = {n: load_cues(c, 42, n) for n in (HD, H_, "Hybrid (H + HGB-D)")}
    for n, o in ((HD, HD), (H_, H_), (FUS, "Hybrid (H + HGB-D)")):
        print(c, n, "equals the saved cues:", all(np.array_equal(r[2][n][k], old[o][k][r[1]]) for k in r[2][n]))
    print(c, "one fold", round(time.time() - t0), "s")


if __name__ == "__main__":
    if ARGS[0] == "selftest":
        selftest(ARGS[1])
    else:
        for sd in (int(x) for x in ARGS[1].split(",")):
            run(ARGS[0], sd, int(os.environ.get("JOBS", "2")))
