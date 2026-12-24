import os, sys, json
import numpy as np, pandas as pd
import devcheck_replication as dr
import mx_burden as mb
from devcheck_ctl import cohort_meta, full_ev, load_cues, OUTC
NEW = os.path.join("results_devcheck", "newref"); C = "twente"; SHORT = json.load(open(os.path.join(NEW, "names.json")))
for d in ("chancecorr", "patient_units", "terms"):
    os.makedirs(os.path.join(NEW, "twente", d), exist_ok=True)
ev = full_ev(cohort_meta(C)); si, esi, ns = mb._index(ev); fog = ev.fog.astype(bool); bc = lambda a: np.bincount(si, weights=np.asarray(a, float), minlength=ns); per = lambda a: np.bincount(esi, weights=a, minlength=ns)
for sd in (42, 1, 2, 3, 4):
    z = np.load(os.path.join(NEW, "cues", f"{C}_seed{sd}.npz")); cc, fo, pu, rows = {}, {"fogw": bc(fog)}, {}, []
    for n, s in SHORT.items():
        q = {k: np.asarray(v, bool) for k, v in load_cues(C, sd, n).items()}
        for tag, pt in (("eq", "equal"), ("ten", "ten")):
            m = list(zip(z[f"{n}|mix|{tag}|keys"], z[f"{n}|mix|{tag}|w"])); g = lambda w: sum(a * z[f"{n}|burden|{k}|timely|{w}"].astype(float) for k, a in m); K = f"{pt}|{s}|"; f = lambda h: sum(a * h(q["burden", str(k)]) for k, a in m)
            pu[K + "obs"], pu[K + "null"], pu[K + "fd"] = per(g("obs")), per(g("null")), f(lambda v: mb.false_deliveries(ev, v)); pu[K + "fogon"], pu[K + "nonfogon"], pu[K + "on"] = f(lambda v: bc(v & fog)), f(lambda v: bc(v & ~fog)), f(bc)
            if tag == "eq":
                def st(v):
                    d = ev.deliveries(v, mb.GAP_W); return bc(d & ~(np.r_[False, d[:-1]] & ~ev.first))
                cc[s + "|obs"], cc[s + "|null"], cc[s + "|deliv"], cc[s + "|fd"], cc[s + "|cueon"] = g("obs"), g("null"), f(st), pu[K + "fd"], f(np.mean); fo[s] = pu[K + "fogon"]
        for (v, k), cue in q.items():
            lc = mb.light_counts(ev, cue); r = {"controller": n, "variant": v, "key": k, "subject": ev.subjects, "episodes": lc["episodes"], "hours": lc["windows"] * 0.5 / 3600, "windows": lc["windows"], "on_windows": lc["on_windows"], "fd": lc["fd"], "timely_lead1": lc["timely_lead1"], "timely_raw": lc["timely_raw"], "fog_windows": bc(fog), "fog_on": bc(fog & cue), "reference": "control times"}
            for u, col, nul in (("timely", "timely_lead1", "null_lead1"), ("single runs", "timely_raw", "null_raw")):
                assert np.allclose(per(z[f"{n}|{v}|{k}|{u}|obs"].astype(float)), lc[col], atol=1e-4); r[nul] = per(z[f"{n}|{v}|{k}|{u}|null"].astype(float))
            rows.append(pd.DataFrame(r))
    h = np.bincount(si, minlength=ns) * 0.5 / 3600; cc.update(esi=esi, hours=h, ftype=ev.ftype[ev.es].astype(str), ref="control times", cstar=0.0); pu.update(ep=np.bincount(esi, minlength=ns).astype(float), hours=h, fog=bc(fog), n=np.bincount(si, minlength=ns).astype(float))
    np.savez(os.path.join(NEW, "twente", "chancecorr", f"{C}_seed{sd}.npz"), **cc); np.savez(os.path.join(NEW, "twente", "chancecorr", f"{C}_seed{sd}_fog.npz"), **fo); np.savez(os.path.join(NEW, "twente", "patient_units", f"{C}_seed{sd}.npz"), **pu); pd.concat(rows, ignore_index=True).to_csv(os.path.join(NEW, "twente", "terms", f"seed{sd}.csv"), index=False); print(sd, "done", flush=True)
