import os, pickle, json
from devcheck_ctl import ARGS, ROOT, np, pd, m3, m4, HD, A_, H_, D_, OUTC, COHORTS, cohort_meta, full_ev, load_cues

OUTE = os.path.join(ROOT, "results_devcheck", "episodes"); os.makedirs(OUTE, exist_ok=True)
NAMES = (D_, HD, H_, A_)
DP = "D, primary operating point"
TYPES = {"tdcsfog": ["start hesitation", "turn", "walking"], "defog": ["start hesitation", "turn", "walking"], "fogstar": ["shuffling", "trembling", "akinesia"]}
BINS = ((1, 1, "0.5 s"), (2, 2, "1 s"), (3, 3, "1.5 s"), (4, 5, "2-2.5 s"), (6, 9, "3-4.5 s"), (10, 19, "5-9.5 s"), (20, 10 ** 6, ">= 10 s"))
NULLS = int(os.environ.get("NULLS", "500"))


def primary_cue(c):
    p = os.path.join(m3.CK, "run_AG4_pre8_seed42.pkl") if c == "twente" else os.path.join(m4.OUT, c, "checkpoints", "run_F4_pre8_seed42.pkl")
    r = pickle.load(open(p, "rb"))
    return r["cues"]["controller"], r["score"]


def reference(c):
    if c == "twente":
        return "R-ACT"
    return json.load(open(os.path.join(ROOT, "reference_selection", c, "refs_primary.json")))["primary_reference"]["coverage_%"]


def flags(ev, cue):
    cs = np.r_[0, np.cumsum(cue)]
    det = (cs[ev.ee] - cs[ev.es]) > 0
    nxt = np.minimum.accumulate(np.where(cue, np.arange(ev.n), 10 ** 9)[::-1])[::-1]
    lat = np.where(det, nxt[ev.es] - ev.es, -1)
    bk = np.where(ev.back >= 0, cue[np.maximum(ev.back, 0)], False)
    return det, m3.timely_flags(ev, bk), lat, (cs[ev.ee] - cs[ev.es])


def weights(xs, x):
    o = np.argsort(xs); s = np.asarray(xs)[o]
    x = float(np.clip(x, s[0], s[-1])); j = int(np.clip(np.searchsorted(s, x) - 1, 0, len(s) - 2))
    w = 0.0 if s[j + 1] == s[j] else (x - s[j]) / (s[j + 1] - s[j])
    return o[j], o[j + 1], w


def equal_flags(ev, cues, cstar):
    ks = [k for k in cues if k[0] == "burden"]
    i, j, w = weights([cues[k].mean() for k in ks], cstar)
    a, b = flags(ev, cues[ks[i]]), flags(ev, cues[ks[j]])
    return {"det": (1 - w) * a[0] + w * b[0], "tim": (1 - w) * a[1] + w * b[1], "on": (1 - w) * a[3] + w * b[3]}


def build(c):
    meta = cohort_meta(c); ev = full_ev(meta)
    cs = float(pd.read_csv(os.path.join(OUTC, c, "seed42", "terms_base.csv"), nrows=1)["c_star"].iloc[0])
    cue, score = primary_cue(c)
    d, t, lat, on = flags(ev, cue)
    E = pd.DataFrame({"cohort": c, "subject": ev.esubj, "es": ev.es, "windows": ev.ee - ev.es, "ftype": ev.ftype[ev.es], "med": meta["med"].to_numpy()[ev.es] if "med" in meta else -1,
                      "from_seg_start": ev.es - ev.ea, "has_pre": ev.has_pre, f"{DP}|det": d, f"{DP}|tim": t, f"{DP}|on": on, "latency": lat,
                      "on_before": np.where(ev.es > ev.ea, cue[np.maximum(ev.es - 1, 0)], False)})
    for n in NAMES:
        f = equal_flags(ev, load_cues(c, 42, n), cs)
        for k, v in f.items():
            E[f"{n}|{k}"] = v
    R = m4.FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy() if "element" in meta else None)
    ref, rng = reference(c), np.random.default_rng(20261212)
    nd = np.zeros(len(E)); nt = np.zeros(len(E))
    for _ in range(NULLS):
        v = R.surrogate_values(ref, cue, rng) if not (c == "twente") else R.surrogate_values("R-ACT", cue, rng)
        nd += np.add.reduceat(v[:R.n_ep].astype(np.int64), R.ep_ptr) > 0
        nt += m3.timely_flags(ev, v[R.n_ep:].reshape(R.back_idx.shape) & R.back_ok)
    E["null_det"] = nd / NULLS; E["null_tim"] = nt / NULLS; E["reference"] = ref
    E.to_csv(os.path.join(OUTE, f"episodes_{c}_seed42.csv"), index=False)
    print(c, len(E), ref, "coverage", round(100 * d.mean(), 1), "null", round(100 * E.null_det.mean(), 1), flush=True)


if __name__ == "__main__":
    for c in (ARGS[0].split(",") if ARGS else COHORTS):
        build(c)
