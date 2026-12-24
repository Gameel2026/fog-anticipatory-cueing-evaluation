import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.abspath(__file__))
RC = os.path.join(ROOT, "results_devcheck", "controllers")
RD = os.path.join(ROOT, "results_devcheck")
OUT = os.path.join(ROOT, "paper_v2", "figures"); os.makedirs(OUT, exist_ok=True)
MM = 1 / 25.4
COL = {"H": "#257de0", "D*": "#f47230", "HGB-D": "#00b894", "A": "#f2a600"}
MK = {"H": "o", "D*": "s", "HGB-D": "^", "A": "D"}
INK, INK2, GRID = "#191919", "#5c5c5c", "#e3e3e3"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "legend.fontsize": 6.5, "axes.titlesize": 7.5})
NAME = {"twente": "Twente", "tdcsfog": "tdcsfog", "defog": "defog", "fogstar": "FoG-STAR", "multimodal": "Multimodal", "daphnet": "DAPHNET", "stanford": "Stanford", "abc": "ABC"}
ORDER = ["twente", "tdcsfog", "daphnet", "multimodal", "fogstar", "defog"]


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5); ax.set_axisbelow(True)


def tag(ax, t, x=-0.12, y=1.04):
    ax.text(x, y, t, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK, va="bottom")


def save(fig, name):
    for ext in ("pdf", "png", "tif"):
        if ext == "tif":
            import io
            from PIL import Image
            b = io.BytesIO(); fig.savefig(b, format="png", dpi=300, facecolor="white"); b.seek(0)
            Image.open(b).convert("RGB").save(os.path.join(OUT, f"{name}.tif"), compression="tiff_lzw", dpi=(300, 300))
        else:
            fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


R19 = os.path.join(RD, "v19"); R20 = os.path.join(RD, "v20")
LB = {"H": "GB-preFoG", "HGB-D": "GB-detect", "A": "RF-preFoG", "D*": "RF-detect"}
CIT = os.environ.get("CIT", "21,19").split(",")


def fig1():
    fig = plt.figure(figsize=(170 * MM, 160 * MM))
    ax = fig.add_axes([0, 0.665, 1, 0.335]); ax.set_xlim(0, 170); ax.set_ylim(0, 53.6); ax.axis("off"); ax.text(1, 52.8, "a", fontsize=9, fontweight="bold", va="top")

    def box(x, y, w, h, title, body, fc="#f4f6f8", ec="#8a96a3"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.6)); ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=6.8, fontweight="bold", color=INK); ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=6, color=INK, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2, shrinkA=0, shrinkB=0, mutation_scale=7))
    W, H, top, bot = 37, 20.5, 28.5, 1.5; xs = [3, 46, 89, 132]
    box(xs[0], top, W, H, "Data", "Eight public cohorts\nlaboratory, semi-free\nliving and home\none wearable sensor each\n0.5 s windows, causal filter")
    box(xs[1], top, W, H, "Controllers", "Leave-one-participant-out\nrandom forest (RF) or gradient\nboosting (GB), trained on a\ndetection or a pre-FoG target:\nRF- or GB-detect, -preFoG")
    box(xs[2], top, W, H, "Operating points", "Thresholds and smoothing\nfrom training participants\ncomparison at equal cue-on\ntime and at matched false-\ndelivery rate")
    box(xs[3], top, W, H, "Scoring", "Two published rules\ntimely starts of merged\ndeliveries\nunnecessary cues per hour\nFoG time under the cue")
    for i in range(3):
        arrow(xs[i] + W + 0.8, top + H / 2, xs[i + 1] - 0.8, top + H / 2)
    box(xs[3], bot, W, H, "Matched reference", "Same rule applied at\nmatched control times\nof the same participant\nvalidated on synthetic\ncues (panel c)", fc="#fdf3e7", ec="#d9a066")
    box(xs[2], bot, W, H, "Inference", "Participants as units\n95% confidence intervals\nthat include the uncertainty\nof the reference\nfive random seeds", fc="#fdf3e7", ec="#d9a066")
    box(xs[1], bot, W, H, "Separability", "Pre-FoG windows against\nmatched no-FoG windows\npair AUC and divergence\non held-out participants\nadded sensor sources", fc="#eaf4ec", ec="#7fb38a")
    box(xs[0], bot, W, H, "Robustness", "Onset shifts, lead, merge\ngap, cue-on target,\nmedication state, seeds,\nsingle participants,\nTwente added", fc="#eef0f7", ec="#8f97c2")
    arrow(xs[3] + W / 2, top - 0.8, xs[3] + W / 2, bot + H + 0.8); arrow(xs[3] - 0.8, bot + H / 2, xs[2] + W + 0.8, bot + H / 2); arrow(xs[1] + W / 2, top - 0.8, xs[1] + W / 2, bot + H + 0.8)

    bx = fig.add_axes([0.235, 0.418, 0.50, 0.228]); fig.text(0.006, 0.648, "b", fontsize=9, fontweight="bold", va="top"); bx.set_xlim(-10, 4); bx.set_ylim(-0.5, 6.1); bx.set_yticks([])
    for sp in ("top", "right", "left"):
        bx.spines[sp].set_visible(False)
    bx.add_patch(Rectangle((0, -0.5), 4, 6.2, fc="#d6d6d6", ec="none")); bx.text(2, 5.75, "FoG", ha="center", fontsize=6.2); bx.axvline(0, color=INK, lw=0.7, ls=":")
    Z = [(4.75, -4, -1, "Timely start", "a merged delivery must start in\nthis zone and still be on at onset"), (3.75, -6, -0.5, f"Three-window rule [{CIT[0]}]", "three consecutive cued windows\nmust end in this zone"), (2.75, -2, -0.5, f"Single-window rule [{CIT[1]}]", "one cued window\nmust end in this zone")]
    for y, a, b, n, t in Z:
        bx.add_patch(Rectangle((a, y - 0.17), b - a, 0.34, fc="#257de0", ec="none", alpha=0.45)); bx.text(-10.3, y, n, ha="right", va="center", fontsize=6.4, color=INK); bx.text(4.3, y, t, ha="left", va="center", fontsize=6, color=INK2, linespacing=1.15)
    E = [(1.6, [(-3, 4)], "Cue started 3 s before onset", "credited by all three"), (0.7, [(-9, -1.6), (-0.9, 4)], "Cue on since 9 s, brief gap", "credited by both published rules,\nnot a timely start"), (-0.2, [(0.5, 4)], "Cue after onset", "credited by none")]
    for y, sg, n, t in E:
        for a, b in sg:
            bx.plot([a, b], [y, y], color=INK, lw=3.4, solid_capstyle="butt")
        bx.text(-10.3, y, n, ha="right", va="center", fontsize=6.4); bx.text(4.3, y, t, ha="left", va="center", fontsize=6, color=INK2, style="italic", linespacing=1.15)
    bx.axhline(2.2, color=GRID, lw=0.6); bx.set_xticks(range(-10, 5, 2)); bx.set_xlabel("Time from FoG onset (s)", fontsize=6.6, labelpad=1.5)

    cx = fig.add_axes([0, 0, 1, 0.372]); cx.set_xlim(0, 170); cx.set_ylim(0, 61); cx.axis("off"); cx.text(1, 60, "c", fontsize=9, fontweight="bold", va="top")
    x0, sc = 38, 2.95; X = lambda t: x0 + sc * t
    cx.text(X(0), 58.5, "Recordings of one participant during the same task element", fontsize=6.6, fontweight="bold", va="top")
    S = [(46, "Recording with FoG", [(9.5, 16)], 12, "onset", True), (35, "Same element, no FoG", [(3, 5), (10, 13)], 12.5, "control", True), (25, "Same element, no FoG", [(6, 8.5), (17, 20)], 11.5, "control", False), (15, "Same element, no FoG", [(1, 3), (8.5, 12.3)], 12, "control", True)]
    for y, n, cues, t, k, ok in S:
        cx.add_patch(Rectangle((X(0), y - 1.6), sc * 22, 6.2, fc="#f4f6f8", ec="#c9d0d8", lw=0.5)); cx.text(X(0) - 1.5, y + 1.5, n, ha="right", va="center", fontsize=6.3)
        if k == "onset":
            cx.add_patch(Rectangle((X(t), y - 1.6), sc * 5, 6.2, fc="#d6d6d6", ec="none")); cx.text(X(t + 3.6), y + 2.9, "FoG", ha="center", va="center", fontsize=6)
        cx.add_patch(Rectangle((X(t - 4), y + 3.2), sc * 3, 1.2, fc="#257de0", ec="none", alpha=0.35))
        for a, b in cues:
            cx.plot([X(a), X(b)], [y + 0.3, y + 0.3], color=INK, lw=3.0, solid_capstyle="butt")
        cx.plot([X(t)] * 2, [y - 1.6, y + 4.6], color="#b03a36" if k == "onset" else "#8a5a12", lw=1.1, ls="-" if k == "onset" else (0, (2, 1.2)))
        cx.text(X(22) + 2, y + 1.5, ("FoG onset: " if k == "onset" else "Control time: ") + ("credited" if ok else "not credited"), va="center", fontsize=6.3, color=INK if ok else INK2, fontweight="bold" if ok else "normal")
    cx.annotate("", (X(12), 10.2), (X(0), 10.2), arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK2, mutation_scale=6)); cx.text(X(6), 9.4, "similar time in the element", ha="center", va="top", fontsize=6, color=INK2)
    cx.plot([X(13.6), X(15.2)], [9.9, 9.9], color=INK, lw=3.0, solid_capstyle="butt"); cx.text(X(15.6), 9.9, "cue on", va="center", fontsize=6); cx.add_patch(Rectangle((X(18.0), 9.3), sc * 1.6, 1.2, fc="#257de0", ec="none", alpha=0.35)); cx.text(X(19.9), 9.9, "scoring zone", va="center", fontsize=6)
    cx.add_patch(FancyBboxPatch((3, 0.9), 164, 4.6, boxstyle="round,pad=0.3,rounding_size=1.0", fc="#fdf3e7", ec="#d9a066", lw=0.6)); cx.text(85, 3.2, "Expected credit of this onset = share of its control times that are credited (here 2 of 3).   Approach = credited share of all onsets − mean expected credit", ha="center", va="center", fontsize=6.3)
    save(fig, "Figure1")


def ci(ax, x, y, lo, hi, c, mk, face=None, s=16, horizontal=True, **k):
    (ax.hlines if horizontal else ax.vlines)(y if horizontal else x, lo, hi, color=c, lw=0.8, zorder=2); ax.scatter([x], [y], s=s, marker=mk, facecolor=face or c, ec=c if face else "white", lw=0.7 if face else 0.4, zorder=3, **k)


def fig2():
    P = pd.read_csv(os.path.join(R19, "published_rules.csv")); C = pd.read_csv(os.path.join(R19, "cascade.csv")); B = pd.read_csv(os.path.join(R19, "published_where.csv"))
    D = pd.read_csv(os.path.join(RD, "v21", "three_parts.csv")); D = D[D["operating point"].astype(str) == "own"]; F = pd.read_csv(os.path.join(RD, "v21", "sensor_free_cue.csv")); F = F[(F["set"] == "four labelled") & (F.controller == "GB-preFoG")]
    P_ = pd.read_csv(os.path.join(RD, "pardoel", "configurations.csv")); PC = ("#1f4e79", "#7fb0dd", "#f47230"); PN = ("General cueing: credit at any moment", "Situation: added at comparable\nmoments without FoG", "Approach: added only\nbefore episodes")
    fig = plt.figure(figsize=(170 * MM, 146 * MM)); gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.40, wspace=0.08, left=0.235, right=0.985, top=0.955, bottom=0.08)
    rows = [("Five cohorts", "five", q) for q in ("GB-preFoG", "GB-detect", "RF-preFoG", "RF-detect")] + [(None, None, None)] + [(l, k, q) for l, k in (("Three laboratory", "three"), ("At home", "home"), ("Two further", "two further")) for q in ("GB-preFoG", "GB-detect")] + [(None, None, None), ("Published specification", "model", ""), ("Task only, no sensor *", "free", "")]
    y = -np.arange(len(rows), dtype=float)
    for j, (r, t) in enumerate((("three_windows_6s", "Three-window rule"), ("single_window_2s", "Single-window rule"))):
        ax = fig.add_subplot(gs[0, j]); lb = []
        for k, (l, st_, q) in enumerate(rows):
            lb.append("" if l is None else f"{l}, {q}" if q else l)
            if l is None:
                continue
            if st_ == "model" and j == 1:
                ax.text(1.5, y[k], "three-window rule only", ha="left", va="center", fontsize=5.8, color=INK2); continue
            v = P_[(P_["set"] == "five") & (P_.configuration == "a")].iloc[0].rename({"credited before onset": "credited", "credited before onset lo": "credited lo", "credited before onset hi": "credited hi"}) if st_ == "model" else F[(F.cue == "steady") & (F["rule"] == r)].iloc[0] if st_ == "free" else D[(D["set"] == st_) & (D.controller == q) & (D["rule"] == r)].iloc[0]; x0 = 0
            for p, c in zip(("general", "situation", "approach"), PC):
                w = max(v[p], 0); ax.barh(y[k], w, left=x0, height=0.66, color=c, ec="white", lw=0.6, zorder=2)
                if w >= 4: ax.text(x0 + w / 2, y[k], f"{w:.0f}", ha="center", va="center", fontsize=5.8, color="white" if c == PC[0] else INK, zorder=4)
                x0 += w
            ax.plot([v["credited lo"], v["credited hi"]], [y[k] - 0.42] * 2, color=INK, lw=0.7, zorder=3); ax.text(max(v["credited hi"], x0) + 1.5, y[k], f"{v.credited:.0f}", va="center", fontsize=6.2, fontweight="bold", color=INK)
        ax.set_yticks([a for a, b in zip(y, lb) if b]); ax.set_yticklabels([b for b in lb if b] if j == 0 else [], fontsize=6.3); ax.set_xlim(0, 100); ax.set_ylim(y[-1] - 0.7, 0.7); ax.set_xlabel("Episodes (%)"); ax.set_title(t, fontsize=7.4, pad=4); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0); tag(ax, "ab"[j], -0.60 if j == 0 else -0.03, 1.0)
    fig.legend([Rectangle((0, 0), 1, 1, fc=c) for c in PC], PN, frameon=False, ncol=3, loc="center", bbox_to_anchor=(0.6, 0.458), handlelength=1.0, handleheight=0.9, columnspacing=1.8)
    A = pd.read_csv(os.path.join(RD, "v21", "approach_share_by_measure.csv")); A = A[A.exclusion == 4.0]; A["point"] = A.point.astype(float, errors="ignore"); lv = [0.05, 0.10, 0.20, 0.30, 0.40]
    g2 = fig.add_gridspec(1, 5, left=0.075, right=0.665, top=0.375, bottom=0.085, width_ratios=[1, 1, 0.16, 1, 1], wspace=0.10); g3 = fig.add_gridspec(1, 1, left=0.745, right=0.985, top=0.375, bottom=0.085); X = np.arange(5)
    for j, (c0, t, T) in enumerate(((0, "three", "Three laboratory cohorts"), (3, "five", "Five cohorts"))):
        for i, q in enumerate(("GB-preFoG", "GB-detect")):
            ax = fig.add_subplot(g2[0, c0 + i]); Q = A[(A["set"] == t) & (A.controller == q)]; Q = Q[pd.to_numeric(Q.point, errors="coerce").isin(lv)].copy(); Q["p"] = pd.to_numeric(Q.point); Q = Q.sort_values("p"); u = Q[Q["rule"] == "3W"]; w = Q[Q["rule"] == "1W"]
            for o, y0, k, col, mk, ls, lw, lab in ((-0.17, u, "rule share", "#3b5f8a", "o", "-", 1.0, "Three-window rule"), (0.0, w, "rule share", "#7fb0dd", "s", "-", 1.0, "Single-window rule"), (0.17, u, "timely share", "#6a4ce2", "^", "-", 1.5, "Timely starts")):
                ax.plot(X + o, y0[k], color=col, lw=lw, ls=ls, marker=mk, ms=4.0, mec="white", mew=0.4, zorder=3, label=lab); ax.vlines(X + o, y0[k + " lo"], y0[k + " hi"], color=col, lw=0.7, zorder=2)
            ax.set_ylim(0, 100); ax.set_xlim(-0.5, 4.5); ax.set_xticks(X); ax.set_xticklabels([5, 10, 20, 30, 40], fontsize=6); ax.set_title(q, fontsize=6.4, pad=2); clean(ax)
            if i == 0: tag(ax, "cd"[j], -0.42 if j == 0 else -0.16, 1.0)
            if i == 0 and j == 0: ax.set_ylabel("Share of the credit from the\napproach of the episode (%)", labelpad=1)
            else: ax.set_yticklabels([])
            if (i, j) == (0, 1): ax.legend(frameon=False, loc="upper left", fontsize=5.6, handlelength=1.6, labelspacing=0.25, borderaxespad=0.1, handletextpad=0.4)
        mid = 0.222 if j == 0 else 0.523
        fig.text(mid, 0.402, T, ha="center", fontsize=7.0, color=INK); fig.text(mid, 0.030, "Time with the cue on (%)", ha="center", fontsize=6.6, color=INK)
    st = ["single cue runs", "merged deliveries", "matched false deliveries", "chance subtracted"]; ax = fig.add_subplot(g3[0]); g = C[C.set == "five"].set_index(["quantity", "stage"])
    for q, dx in (("H", -0.05), ("HGB-D", 0.05)):
        v = g.loc[q].loc[st]; x = np.arange(4) + dx; ax.plot(x, v.est, color=COL[q], lw=1.3, marker=MK[q], ms=4.4, mec="white", mew=0.5, zorder=3, label=LB[q]); ax.vlines(x, v.lo, v.hi, color=COL[q], lw=0.8, zorder=2)
        for i, e in enumerate(v.est):
            ax.annotate(f"{e:.1f}", (x[i], e), xytext=(6, 5) if q == "H" else (-5, -10), textcoords="offset points", ha="left" if q == "H" else "right", fontsize=5.8, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Single\ncue runs", "Merged\ndeliveries", "Matched\nrate", "Reference\nsubtracted"], fontsize=5.9); ax.set_xlim(-0.75, 3.5); ax.set_ylim(0, 27); ax.set_ylabel("Timely starts (% of episodes)", labelpad=1); clean(ax); tag(ax, "e", -0.20, 1.0); ax.legend(frameon=False, loc="upper right")
    save(fig, "Figure2")


def fig3():
    import re
    E = pd.read_csv(os.path.join(R19, "equal_cueon.csv")); E = E[E.point == "eq"].set_index(["set", "quantity"]); K = pd.read_csv(os.path.join(RD, "newref", "tables", "target_cost_all_sets.csv")).set_index(["set", "contrast"]); num = lambda s: [float(v) for v in re.findall(r"-?\d+\.?\d*", s)]
    kn = {"five": "original five", "six": "original six", "three": "three laboratory"}; ln = {"five": "Five cohorts", "six": "Six cohorts", "two further": "Two further", "home": "defog (home)"}
    fig = plt.figure(figsize=(170 * MM, 134 * MM)); gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.13, left=0.125, right=0.985, top=0.955, bottom=0.085)
    rows = ["tdcsfog", "daphnet", "multimodal", "fogstar", "home", "five", "stanford", "abc", "two further"]; y = np.array([9.4, 8.4, 7.4, 6.4, 5.4, 4.3, 2.8, 1.8, 0.7]); big = ("five", "six", "two further")

    def finish(ax, ys, rr, xl, first, ref, t, xoff):
        ax.axvline(ref, color=INK2, lw=0.6, zorder=1); ax.set_yticks(ys); ax.set_yticklabels([ln.get(s, NAME.get(s, s)) for s in rr] if first else []); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0); ax.set_xlabel(xl); tag(ax, t, xoff, 1.0); ax.set_ylim(ys.min() - 0.6, ys.max() + 0.6)
        if first:
            for tl, s in zip(ax.get_yticklabels(), rr):
                tl.set_fontweight("bold" if s in big else "normal")
    for j, xl in enumerate(("Timely starts above matched\nmoments, GB-preFoG − GB-detect (pp)", "Unnecessary cues per hour,\nGB-preFoG − GB-detect", "FoG time under the cue,\nGB-preFoG − GB-detect (pp)")):
        ax = fig.add_subplot(gs[0, j])
        for k, s in enumerate(rows):
            if j == 0:
                r = E.loc[(s, "H - HGB-D")]; e, lo, hi = r.est, r.lo, r.hi
            else:
                e, lo, hi = num(K.loc[(kn.get(s, s), "H - HGB-D")].iloc[j - 1])
            ci(ax, e, y[k], lo, hi, INK if s in big else COL["H"], "D" if s in big else "o", s=24 if s in big else 15)
        ax.axhline(3.55, color=GRID, lw=0.7); finish(ax, y, rows, xl, j == 0, 0, "abc"[j], -0.42 if j == 0 else -0.05)
    ax = fig.add_subplot(gs[1, 0]); sets = [("three", "Three lab."), ("five", "Five"), ("home", "Home"), ("two further", "Two further")]
    for k, (s, _) in enumerate(sets):
        for q, off in zip(("H", "HGB-D", "A", "D*"), (0.27, 0.09, -0.09, -0.27)):
            r = E.loc[(s, q)]; ci(ax, r.est, 3 - k + off, r.lo, r.hi, COL[q], MK[q], s=15, label=LB[q] if k == 0 else None)
    ax.axvline(0, color=INK2, lw=0.6); ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels([n for _, n in sets]); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0); ax.set_ylim(-0.5, 3.9); ax.set_xlabel("Timely starts above matched moments (pp)"); tag(ax, "d", -0.42, 1.0); ax.legend(frameon=False, ncol=4, loc="upper center", fontsize=5.8, handletextpad=0.0, columnspacing=0.5, borderaxespad=0.0)
    r2 = ["twente", "tdcsfog", "daphnet", "multimodal", "fogstar", "home", "six", "stanford", "abc", "two further"]; y2 = np.array([10.4, 9.4, 8.4, 7.4, 6.4, 5.4, 4.3, 2.8, 1.8, 0.7])
    for j, (a, b, c, xl, ref) in enumerate((("ratio of false deliveries H/A", "ratio of false deliveries HGB-D/D*", 0, "Ratio of unnecessary cues,\nboosting / random forest", 1), ("H - A", "HGB-D - D*", 1, "FoG time under the cue,\nboosting − random forest (pp)", 0))):
        ax = fig.add_subplot(gs[1, 1 + j])
        for k, s in enumerate(r2):
            for q, off, col, mk, l in ((a, 0.18, COL["H"], "o", "Pre-FoG target"), (b, -0.18, COL["HGB-D"], "^", "Detection target")):
                e, lo, hi = num(K.loc[(kn.get(s, s), q)].iloc[c]); ci(ax, e, y2[k] + off, lo, hi, col, mk, s=22 if s in big else 13, label=l if k == 0 else None)
        ax.axhline(3.55, color=GRID, lw=0.7); finish(ax, y2, r2, xl, False, ref, "ef"[j], -0.05)
        if j == 0:
            ax.set_yticks(y2); ax.set_yticklabels([ln.get(s, NAME.get(s, s)) for s in r2], fontsize=6.2); hh, ll = ax.get_legend_handles_labels()
            for tl, s in zip(ax.get_yticklabels(), r2):
                tl.set_fontweight("bold" if s in big else "normal")
            p = ax.get_position(); ax.set_position([p.x0 + 0.085, p.y0, p.width - 0.06, p.height])
        else:
            p = ax.get_position(); ax.set_position([p.x0 + 0.035, p.y0, p.width - 0.035, p.height])
    fig.legend(hh, ll, frameon=False, ncol=2, loc="center", bbox_to_anchor=(0.72, 0.487), handletextpad=0.2, columnspacing=1.6)
    save(fig, "Figure3")


def fig4():
    rows = []
    for c in ORDER:
        b = pd.read_csv(os.path.join(RD, f"{c}__bound_all.csv"))
        r = b[b.quantity == "D [A]"].iloc[0]
        rows.append((c, r.estimate, r.lo, r.hi, int(r.pairs), int(r.patients)))
    fig = plt.figure(figsize=(170 * MM, 72 * MM))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.15, 0.1, 0.62, 1.02, 0.78], wspace=0.0, left=0.105, right=0.985, top=0.9, bottom=0.2)
    S = pd.read_csv(os.path.join(RD, "ssl", "ssl_probe_results.csv"))
    ax = fig.add_subplot(gs[0]); yy = np.arange(len(ORDER))[::-1].astype(float)
    for k, c in enumerate(ORDER):
        P = pd.read_csv(os.path.join(RD, f"{c}__pair_auc_halves.csv")).set_index("quantity")
        for q, off, mk, col, lab in (("pair AUC, RF A", 0.17, "o", "#257de0", "Random forest"), ("pair AUC, MiniRocket + ridge", -0.17, "^", "#f47230", "MiniRocket")):
            r = P.loc[q]; ax.hlines(yy[k] + off, r.lo, r.hi, color=col, lw=0.8)
            ax.scatter([r.estimate], [yy[k] + off], s=13, marker=mk, color=col, ec="white", lw=0.4, zorder=3, label=lab if k == 0 else None)
        if c in ("tdcsfog", "defog"):
            for q, mk, fc, lab in (("pair AUC, SSL probe", "s", "#6a4ce2", "Self-supervised encoder"), ("pair AUC, random encoder probe", "s", "white", "Random-weight encoder")):
                v = float(S[(S.cohort == c) & (S.quantity == q)].estimate.iloc[0])
                ax.scatter([v], [yy[k]], s=12, marker=mk, facecolor=fc, ec="#6a4ce2", lw=0.6, zorder=4, label=lab if c == "tdcsfog" else None)
    ax.axvline(0.5, color=INK2, lw=0.6)
    ax.set_yticks(yy); ax.set_yticklabels([f"{NAME[r[0]]} ({r[4]})" for r in rows], fontsize=6.2)
    ax.set_xlim(0.4, 0.97); ax.set_xlabel("Pair AUC, held-out participants,\npre-FoG vs matched non-FoG windows"); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper right", fontsize=5.2, handletextpad=0.1, borderaxespad=0.0, bbox_to_anchor=(1.06, 1.02), labelspacing=0.3)
    fig.text(0.005, 0.95, "a", fontsize=9, fontweight="bold")
    ax = fig.add_subplot(gs[2])
    for k, (c, e, lo, hi, n, p) in enumerate(rows):
        ax.hlines(yy[k], lo, hi, color=INK, lw=0.9)
        ax.scatter([e], [yy[k]], s=16, color="#3f8f5a", ec="white", lw=0.5, zorder=3)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(yy); ax.set_yticklabels([])
    ax.set_xlabel("Divergence estimate $D_{\\mathrm{HP}}$,\nsame pairs"); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.2, 0.55); fig.text(0.41, 0.95, "b", fontsize=9, fontweight="bold")
    src = []
    def grab(f, q, lab):
        b = pd.read_csv(os.path.join(RD, f)); r = b[b.quantity == q].iloc[0]; src.append((lab, r.estimate, r.lo, r.hi))
    grab("twente__bound_all.csv", "dD DET", "Deterioration features, Twente")
    grab("tdcsfog__bound_all.csv", "dD DET", "Deterioration features, tdcsfog")
    grab("defog__bound_all.csv", "dD DET", "Deterioration features, defog")
    grab("twente__stride_bound.csv", "net dD S = dD S - null", "Stride features, Twente")
    grab("tdcsfog__stride_bound.csv", "net dD S = dD S - null", "Stride features, tdcsfog")
    grab("twente__info_bound.csv", "net dD = dD - dD null", "Detection history, Twente")
    grab("tdcsfog__info_bound.csv", "net dD = dD - dD null", "Detection history, tdcsfog")
    grab("daphnet__info_bound.csv", "net dD = dD - dD null", "Thigh and trunk sensors, DAPHNET")
    b = pd.read_csv(os.path.join(RD, "multimodal__info_bound.csv"))
    for blk, lab in (("A vs A + EEG", "EEG"), ("A vs A + EMG", "EMG"), ("A vs A + SC", "Skin conductance")):
        r = b[(b.analysis == blk) & (b.quantity == "net dD = dD - dD null")].iloc[0]; src.append((f"{lab}, Multimodal", r.estimate, r.lo, r.hi))
    grab("multimodal__turn_bound.csv", "net dD T = D[A + DET + T] - shuffled null", "Turning features, Multimodal")
    ax = fig.add_subplot(gs[4])
    ys = np.arange(len(src))[::-1]
    for k, (lab, e, lo, hi) in enumerate(src):
        ax.hlines(ys[k], lo, hi, color=INK, lw=0.8)
        ax.scatter([e], [ys[k]], s=12, color="#7a5cc2", ec="white", lw=0.5, zorder=3)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(ys); ax.set_yticklabels([s[0] for s in src], fontsize=5.8)
    ax.set_xlabel("Gain in $D_{\\mathrm{HP}}$ from the\nadded source"); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    fig.text(0.60, 0.95, "c", fontsize=9, fontweight="bold")
    save(fig, "Figure4")


for f in sys.argv[1:] or ["1", "2", "3"]:
    {"1": fig1, "2": fig2, "3": fig3, "4": fig4}[f]()
    print("Figure", f, "done")
