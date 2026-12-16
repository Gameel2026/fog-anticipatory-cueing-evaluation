import os
from devcheck_ctl import np, pd, m4
from devcheck_labels import R, EV, MP, OUTL

TK = pd.read_csv(os.path.join(R, "tasks.csv"))
rows, rules = [], {}
RULE = {f"{a.__name__}:{b.__name__}+{k}": (a, b, k) for a in (np.floor, np.ceil, np.round) for b in (np.floor, np.ceil, np.round) for k in (0, 1)}
for r in MP[MP.kind.isin(["notype", "defog"])].itertuples(index=False):
    p = os.path.join(R, "train", r.kind, r.Id + ".csv")
    if not os.path.exists(p):
        continue
    d = pd.read_csv(p); e = EV[EV.Id == r.Id].sort_values("Init"); n = len(d); t = d["Time"].to_numpy()
    f = d["Event"].to_numpy() > 0 if r.kind == "notype" else d[["StartHesitation", "Turn", "Walking"]].to_numpy().sum(1) > 0
    task = d["Task"].astype(bool).to_numpy(); tk = TK[TK.Id == r.Id]; iou = {}
    for fs in (1, 50, 100, 128):
        m = np.zeros(n, bool)
        for a, b in zip(tk.Begin, tk.End):
            m[int(round(a * fs)):int(round(b * fs))] = True
        iou[fs] = (m & task).sum() / max((m | task).sum(), 1)
    row = {"kind": r.kind, "Id": r.Id, "columns": ",".join(d.columns), "rows": n, "time_is_row_number": bool(np.array_equal(t, np.arange(n))), "task_iou_100Hz": iou[100], "task_iou_128Hz": iou[128], "task_iou_1Hz": iou[1],
           "events_table": len(e), "event_runs_file": len(m4.runs_of(f)), "last_event_end_s": e.Completion.max() if len(e) else np.nan, "duration_100Hz_s": n / 100, "marked_rows": int(f.sum())}
    if r.kind == "notype":
        for nm, (a, b, k) in RULE.items():
            g = np.zeros(n, bool)
            for x, y in zip(e.Init, e.Completion):
                g[int(a(x)):int(b(y)) + k] = True
            rules.setdefault(nm, []).append((np.array_equal(g, f), int((g != f).sum())))
        g = np.zeros(n, bool)
        for x, y in zip(e.Init, e.Completion):
            g[int(np.floor(x)):int(np.ceil(y)) + 1] = True
        row["marked_rows_outside_events"] = int((f & ~g).sum())
        row["events_without_a_mark"] = int(sum(not f[int(np.floor(x)):int(np.ceil(y)) + 1].any() for x, y in zip(e.Init, e.Completion)))
        row["events_without_a_mark_max_s"] = max([y - x for x, y in zip(e.Init, e.Completion) if not f[int(np.floor(x)):int(np.ceil(y)) + 1].any()], default=0)
    rows.append(row)
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUTL, "notype_verification.csv"), index=False)
pd.set_option("display.width", 220)
for k, g in D.groupby("kind"):
    print("==", k, "files", len(g), "| columns", g["columns"].unique().tolist()); print("Time = row number in all files:", g.time_is_row_number.all(), "| Task flag vs tasks.csv, median IoU at 100/128/1 Hz:", g.task_iou_100Hz.median(), g.task_iou_128Hz.median(), g.task_iou_1Hz.median(), "min at 100 Hz", g.task_iou_100Hz.min())
    print("files with events in table / with marks in file:", (g.events_table > 0).sum(), (g.marked_rows > 0).sum(), "| marks but no table events:", ((g.marked_rows > 0) & (g.events_table == 0)).sum(), "| table events but no marks:", ((g.marked_rows == 0) & (g.events_table > 0)).sum(), "| events ending after the file (100 Hz):", (g.last_event_end_s > g.duration_100Hz_s + 0.02).sum())
N = D[D.kind == "notype"]; print("marked rows not explained by a table event:", int(N.marked_rows_outside_events.sum()), "of", int(N.marked_rows.sum()), "| table events without a mark:", int(N.events_without_a_mark.sum()), "longest s", N.events_without_a_mark_max_s.max())
print(sorted(((sum(a for a, _ in v), -sum(b for _, b in v), k) for k, v in rules.items()), reverse=True)[:6], "of", len(N))
