import os, time
from devcheck_ctl import ROOT, np, pd, m3, m4, Parallel, delayed, cohort_meta, full_ev

OUT = os.path.join(ROOT, "results_devcheck", "twente_align"); os.makedirs(OUT, exist_ok=True)
REPS, SURR = 400, 200


def part(g, lo, hi):
    f = os.path.join(OUT, f"{g}_{lo}.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    meta = cohort_meta("twente"); ev = full_ev(meta); a = meta["act_ref"].to_numpy(); act = meta["act"].to_numpy()
    R = m4.FastRefs(ev, a, a); rows = []
    for rep in range(lo, hi):
        rng = np.random.default_rng([20261212, {"G0": 0, "G-ACT": 1, "G-ANT": 2}[g], rep])
        cue = {"G0": lambda: m3.gen_G0(ev, rng), "G-ACT": lambda: m3.gen_GACT(ev, act, rng), "G-ANT": lambda: m3.gen_GANT(ev, rng)}[g]()
        for k, (obs, mu, q, p) in R.test("R-ALIGN", cue, SURR, rng).items():
            rows.append({"generator": g, "rep": rep, "reference": "R-ALIGN", "metric": k, "observed": obs, "chance": mu, "p": p})
    d = pd.DataFrame(rows); d.to_csv(f, index=False)
    print(time.strftime("%H:%M:%S"), g, lo, "done", flush=True)
    return d


if __name__ == "__main__":
    assert m3.TIMELY_MERGED
    D = pd.concat(Parallel(n_jobs=int(os.environ.get("JOBS", "2")))(delayed(part)(g, i, i + 50) for g in ("G-ACT", "G0", "G-ANT") for i in range(0, REPS, 50)))
    D.to_csv(os.path.join(OUT, "align_raw_pvalues.csv"), index=False)
    print(D.assign(rej=D.p <= 0.05).groupby(["metric", "generator"])["rej"].mean().unstack().round(4).to_string(), "tolerance", 0.05 + 2 * np.sqrt(0.05 * 0.95 / REPS))
