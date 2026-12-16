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
NAME = {"twente": "Twente", "tdcsfog": "tdcsfog", "defog": "defog", "fogstar": "FoG-STAR", "multimodal": "Multimodal", "daphnet": "DAPHNET"}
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


def fig1():
    fig = plt.figure(figsize=(170 * MM, 168 * MM))
    ax = fig.add_axes([0, 0.575, 1, 0.425]); ax.set_xlim(0, 170); ax.set_ylim(0, 70); ax.axis("off")
    tag(ax, "a", 0.005, 0.95)

    def box(x, y, w, h, title, body, fc="#f4f6f8", ec="#8a96a3"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.6))
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=6.8, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 7.2, body, ha="center", va="top", fontsize=6, color=INK, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2, shrinkA=0, shrinkB=0, mutation_scale=7))
    W, H = 37, 27
    xs = [3, 46, 89, 132]
    top = 38
    box(xs[0], top, W, H, "Data", "Six public cohorts\nlaboratory, semi-free\nliving and home\nnative sampling rate\ncausal band-pass filter\n0.5 s windows")
    box(xs[1], top, W, H, "Controllers", "Leave-one-participant-out\nnested out-of-fold scores\nD*: RF, detection target\nHGB-D: HGB, detection target\nA: RF, pre-FoG target\nH: HGB, pre-FoG target")
    box(xs[2], top, W, H, "Operating points", "Hysteresis and smoothing\nchosen on training\nparticipants at a set\ncue-on target\nburden curve of 19 targets\ninterpolated to equal cue-on")
    box(xs[3], top, W, H, "Event scoring", "Cue runs < 2 s apart\nmerged into deliveries\ntimely start 1-4 s before\nonset; false deliveries/h\nFoG time under the cue\nepisode coverage")
    for i in range(3):
        arrow(xs[i] + W + 0.8, top + H / 2, xs[i + 1] - 0.8, top + H / 2)
    bot = 3
    box(xs[3], bot, W, H, "Chance references", "Surrogates of each cue\n(R-CS, R-J4, R-STRAT,\nR-ALIGN, R-ACT)\nvalidated against null\ngenerators and a timing-\nonly positive control", fc="#fdf3e7", ec="#d9a066")
    box(xs[2], bot, W, H, "Inference", "Participant sign-flip tests\ntest-inversion 95% CIs\nHolm within families\nfive seeds; pooled over\ncohorts with measurable\npre-onset information", fc="#fdf3e7", ec="#d9a066")
    box(xs[1], bot, W, H, "Information bound", "Henze-Penrose divergence\non label-matched pre-FoG\nand non-FoG pairs\nparticipant-half cross-fit\nadded sources tested\nagainst shuffled blocks", fc="#eaf4ec", ec="#7fb38a")
    box(xs[0], bot, W, H, "Robustness", "Onset shifts, tolerance\nzones, ON/OFF state,\nFoG types, matched false-\ndelivery rate, forced\nsmoothing, cross-machine\nrefit", fc="#eef0f7", ec="#8f97c2")
    arrow(xs[3] + W / 2, top - 0.8, xs[3] + W / 2, bot + H + 0.8)
    arrow(xs[3] - 0.8, bot + H / 2, xs[2] + W + 0.8, bot + H / 2)
    arrow(xs[1] + W / 2, top - 0.8, xs[1] + W / 2, bot + H + 0.8)

    bx = fig.add_axes([0.07, 0.335, 0.90, 0.20]); clean(bx, None)
    tag(bx, "b", -0.068, 1.0)
    onset, off = 12.0, 16.0
    bx.add_patch(Rectangle((onset - 4, -0.2), 4 + off - onset + 3, 3.9, fc="#f0f0f0", ec="none", zorder=0))
    bx.add_patch(Rectangle((onset, -0.2), off - onset, 3.9, fc="#d6d6d6", ec="none", zorder=0))
    bx.add_patch(Rectangle((onset - 4, 3.35), 3, 0.3, fc="#257de0", ec="none", alpha=0.35, zorder=1))
    bx.text(onset - 2.5, 3.78, "timely window 1-4 s", ha="center", fontsize=6, color="#1a5aa6")
    bx.text((onset + off) / 2, 3.78, "FoG", ha="center", fontsize=6, color=INK)
    bx.text(onset - 4.0, -0.62, "tolerance zone: 4 s before onset to 3 s after the episode", ha="left", fontsize=6, color=INK2, bbox=dict(fc="white", ec="none", pad=0.3), zorder=5)
    rows = [(2.6, [(9.5, 16.0)], "Single cue run starting 2.5 s before onset", "timely under both rules"),
            (1.6, [(4.0, 9.0), (10.0, 16.0)], "Run restarts 2 s before onset after a 1 s gap", "timely only if restarts count"),
            (0.6, [(1.0, 2.5)], "Run that touches no tolerance zone", "false delivery")]
    for y, segs, lab, res in rows:
        for a, b in segs:
            bx.plot([a, b], [y, y], color=INK, lw=3.2, solid_capstyle="butt")
        if len(segs) == 2:
            bx.plot([4.0, 16.0], [y - 0.32, y - 0.32], color="#d9534f", lw=0.8, ls=(0, (2, 1.5)))
            bx.text(4.0, y - 0.62, "merged delivery starts 8 s before onset", fontsize=6, color="#b03a36", zorder=5, bbox=dict(fc="white", ec="none", pad=0.4))
        bx.text(20.2, y + 0.05, lab, fontsize=6.0, color=INK, va="center")
        bx.text(20.2, y - 0.38, res, fontsize=6, color=INK2, va="center", style="italic")
    bx.axvline(onset, color=INK, lw=0.6, ls=":")
    bx.set_xlim(0, 36); bx.set_ylim(-0.9, 4.2); bx.set_yticks([])
    bx.set_xticks([0, 4, 8, 12, 16, 20]); bx.set_xticklabels(["-12", "-8", "-4", "0", "4", "8"])
    bx.set_xlabel("Time from FoG onset (s)", x=0.28)
    bx.spines["left"].set_visible(False)
    bx.spines["bottom"].set_bounds(0, 20)
    cx = fig.add_axes([0, 0, 1, 0.27]); cx.set_xlim(0, 170); cx.set_ylim(0, 44); cx.axis("off")
    cx.text(0.9, 43.5, "c", fontsize=9, fontweight="bold", color=INK, va="top")
    L = [("Surrogate references (observed cue kept, moved in time)", None),
         ("R-CS", "circular shift within the recording segment"), ("R-J4", "shift of 0.5-4 s in either direction"),
         ("R-STRAT", "circular shift within participant and protocol element"),
         ("R-ALIGN", "cue of another participant at the same time since element start"),
         ("R-ACT", "each cue run moved to the same annotated activity (Twente)")]
    R2 = [("Validation generators (400 replicates x 200 surrogates)", None),
          ("G0", "Markov cue, 20-40% cue-on, no FoG information"), ("G-TASK", "cue locked to protocol element starts"),
          ("G-ACT", "cue locked to transitions into locomotion"),
          ("G-TIME", "cue following the onset rate at the same time since\nelement start: timing only, no gait signal"),
          ("G-ANT", "G0 plus starts 1-3 s before 40% of onsets (power)")]
    for x0, rows_ in ((5, L), (89, R2)):
        yy = 40.5
        for k, v in rows_:
            if v is None:
                cx.text(x0, yy, k, fontsize=6.4, fontweight="bold", color=INK, va="top"); yy -= 5.2; continue
            cx.text(x0, yy, k, fontsize=6.0, fontweight="bold", color="#8a5a12", va="top")
            cx.text(x0 + 13, yy, v, fontsize=6.0, color=INK, va="top", linespacing=1.2)
            yy -= 5.2 if "\n" not in v else 8.6
    cx.text(5, 6.0, "A reference is valid for a cohort and metric when it rejects at most 7.18% of cues from every null generator and from G-TIME.\n"
            "Among valid references, the one with the highest G-ANT power is used.", fontsize=6.0, color=INK2, style="italic", va="top")
    save(fig, "Figure1")


def fig2():
    R = pd.read_csv(os.path.join(RC, "inflation_seed42.csv")); R = R[R.block == "cumulative"]
    BC = pd.read_csv(os.path.join(RC, "bca_intervals.csv")); BC = BC[BC.analysis == "inflation (Fig. 2)"]
    st = list(dict.fromkeys(R.stage))
    xl = ["Conven-\ntional", "No\nrestart\nrule", "Merged\ntiming\nrule", "Matched\nfalse-\ndelivery\nrate", "Minus\nvalidated\nchance\nreference"]
    fig, axs = plt.subplots(1, 2, figsize=(170 * MM, 72 * MM), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(st))
    for ax, col, yl in ((axs[0], "apparent anticipation (% of episodes)", "Episodes with a timely cue (%)"), (axs[1], "FoG time under cue (%)", "FoG time under the cue (%)")):
        for c in ("D*", "HGB-D", "A", "H"):
            g = R[R.controller == c].set_index("stage").loc[st]; y = g[col].to_numpy()
            ax.plot(x, y, color=COL[c], lw=1.4 if c == "H" else 1.0, marker=MK[c], ms=4.2, mec="white", mew=0.6, zorder=3 if c == "H" else 2, label=c)
            if col.startswith("apparent"):
                bb = BC[(BC.block == "cumulative") & (BC.quantity == c)]; lo, hi = bb["bca_lo"].to_numpy(), bb["bca_hi"].to_numpy()
                ax.vlines(x[[0, -1]], lo[[0, -1]], hi[[0, -1]], color=COL[c], lw=0.8, zorder=1)
        ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=6); ax.set_ylabel(yl); clean(ax)
    axs[0].set_ylim(0, 45); axs[1].set_ylim(40, 90)
    h = R[R.controller == "H"].set_index("stage").loc[st]
    for i, v in enumerate(h["apparent anticipation (% of episodes)"]):
        axs[0].annotate(f"{v:.1f}", (i, v), xytext=(6, 4) if i < 4 else (-12, 10), textcoords="offset points", ha="left" if i < 4 else "right", fontsize=6.2, color="#1a5aa6")
    for i, v in enumerate(h["FoG time under cue (%)"]):
        if i < 2:
            axs[1].annotate(f"{v:.0f}%", (i, v), xytext=(6, -3 if i == 0 else -10), textcoords="offset points", fontsize=6.2, color="#1a5aa6")
    axs[0].legend(frameon=False, ncol=4, loc="upper right", handlelength=1.6, columnspacing=1.0)
    tag(axs[0], "a", -0.13); tag(axs[1], "b", -0.17)
    fig.tight_layout(w_pad=2.5)
    save(fig, "Figure2")


def fig3():
    E = pd.read_csv(os.path.join(RC, "equal_cueon_by_cohort_seed.csv")); E["seed"] = E["seed"].astype(str)
    L = pd.read_csv(os.path.join(RC, "learner_equal_cueon_5seeds.csv"))
    BC = pd.read_csv(os.path.join(RC, "bca_intervals.csv")); BC = BC[BC.analysis == "false-delivery ratio"].set_index(["block", "quantity"])
    for i, r in L.iterrows():
        q = BC.loc[(r.cohort, "H/A" if r.comparison == "H vs A" else "HGB-D/D*")]; L.loc[i, "ratio_lo"], L.loc[i, "ratio_hi"] = q.bca_lo, q.bca_hi
    K = pd.read_csv(os.path.join(RC, "equal_cueon_chance_corrected_by_cohort.csv")); K["seed"] = K["seed"].astype(str)
    Q = pd.read_csv(os.path.join(RC, "equal_cueon_chance_corrected.csv")); Q["seed"] = Q["seed"].astype(str)
    Q = Q[Q.scope.str.startswith("3 cohorts") & (Q.quantity == "H - D*, false deliveries/h")]
    rows = ORDER + ["pooled3"]
    lab = [NAME.get(c, "Pooled (3)") for c in rows]
    fig = plt.figure(figsize=(170 * MM, 128 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.62, wspace=0.42, left=0.10, right=0.975, top=0.95, bottom=0.09)
    y = np.arange(len(rows))[::-1].astype(float); yy = [y[k] - (0.6 if c == "pooled3" else 0) for k, c in enumerate(rows)]

    def get(j, c):
        if j == 0:
            if c == "twente":
                return None
            g = K[K.cohort == c]; m = g[g.seed == "mean"].iloc[0]
            return g[g.seed != "mean"]["above chance"].to_numpy(), m["above chance"], m["a_lo"], m["a_hi"], m["uncorrected"]
        if c == "pooled3":
            if j == 1:
                m = Q[Q.seed == "mean"].iloc[0]; return Q[Q.seed != "mean"]["est"].to_numpy(), m["est"], m["lo"], m["hi"], None
            g = K[K.cohort == c]; m = g[g.seed == "mean"].iloc[0]
            return g[g.seed != "mean"]["FoG time pp"].to_numpy(), m["FoG time pp"], m["g_lo"], m["g_hi"], None
        v, lo, hi = (("FD/h", "f_lo", "f_hi"), ("FoG time pp", "g_lo", "g_hi"))[j - 1]
        g = E[(E.cohort == c) & (E.contrast == "H - D*")]; m = g[g.seed == "mean"].iloc[0]
        return g[g.seed != "mean"][v].to_numpy(), m[v], m[lo], m[hi], None
    xls = ["Timely starts above chance, H − D* (pp)", "False deliveries/h, H − D*", "FoG time under cue, H − D* (pp)"]
    for j, xl in enumerate(xls):
        ax = fig.add_subplot(gs[0, j])
        for k, c in enumerate(rows):
            r = get(j, c)
            if r is None:
                ap = E[(E.cohort == c) & (E.contrast == "H - D*") & (E.seed == "mean")].iloc[0]["timely pp"]
                ax.scatter([ap], [yy[k]], s=14, facecolor="white", ec=INK2, lw=0.7, zorder=4)
                ax.text(ap + 1.2, yy[k], "no valid reference", fontsize=6, color=INK2, va="center")
                continue
            sd, m, lo, hi, ap = r
            ax.scatter(sd, np.full(len(sd), yy[k] + 0.22), s=5, color=COL["H"], alpha=0.55, lw=0, zorder=2)
            ax.hlines(yy[k], lo, hi, color=INK, lw=0.9, zorder=3)
            ax.scatter([m], [yy[k]], s=22 if c == "pooled3" else 14, marker="D" if c == "pooled3" else "o", color=INK if c == "pooled3" else COL["H"], ec="white", lw=0.5, zorder=4,
                       label=("Above chance" if (j == 0 and k == 1) else None))
            if ap is not None:
                ax.scatter([ap], [yy[k]], s=14, facecolor="white", ec=INK2, lw=0.7, zorder=3, label=("Apparent" if k == 1 else None))
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_yticks(yy); ax.set_yticklabels(lab if j == 0 else [])
        ax.set_xlabel(xl); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        tag(ax, "abc"[j], -0.08 if j else -0.33)
        if j == 0:
            ax.legend(loc="lower right", fontsize=6, frameon=False, handletextpad=0.2, borderaxespad=0.1, bbox_to_anchor=(1.03, 0.10), ncol=1)
    lrows = ORDER + ["pooled, 6 cohorts"]
    llab = [NAME.get(c, "Pooled (6)") for c in lrows]
    yl = np.arange(len(lrows))[::-1].astype(float)
    spec2 = [("FD ratio", "ratio_lo", "ratio_hi", "False-delivery ratio (HGB / RF)", 1.0),
             ("FoG time diff pp", "fg_lo", "fg_hi", "FoG time under cue, HGB − RF (pp)", 0.0),
             ("timely diff pp", "tl_lo", "tl_hi", "Timely above chance, HGB − RF (pp)", 0.0)]
    LC = pd.read_csv(os.path.join(RC, "learner_above_chance_by_cohort.csv"))
    for j, (v, lo, hi, xl, ref) in enumerate(spec2):
        ax = fig.add_subplot(gs[1, j])
        for comp, off, cc, mk in (("H vs A", 0.17, COL["H"], "o"), ("HGB-D vs D*", -0.17, COL["HGB-D"], "^")):
            for k, c in enumerate(lrows):
                r = L[(L.cohort == c) & (L.comparison == comp)].iloc[0]
                yy = yl[k] - (0.6 if c.startswith("pooled") else 0) + off
                if j == 2:
                    if c == "twente":
                        ax.scatter([r[v]], [yy], s=14, marker=mk, facecolor="white", ec=cc, lw=0.7, zorder=3)
                        continue
                    r = LC[(LC.cohort == ("pooled3" if c.startswith("pooled") else c)) & (LC.comparison == comp)].iloc[0]
                    ax.hlines(yy, r["a_lo"], r["a_hi"], color=cc, lw=0.9); ax.scatter([r["above chance"]], [yy], s=14, marker=mk, color=cc, ec="white", lw=0.5, zorder=3)
                    continue
                ax.hlines(yy, r[lo], r[hi], color=cc, lw=0.9)
                ax.scatter([r[v]], [yy], s=14, marker=mk, color=cc, ec="white", lw=0.5, zorder=3, label=("H vs A (pre-FoG target)" if comp == "H vs A" else "HGB-D vs D* (detection target)") if k == 0 else None)
        ax.axvline(ref, color=INK2, lw=0.6)
        ax.set_yticks([yl[k] - (0.6 if c.startswith("pooled") else 0) for k, c in enumerate(lrows)]); ax.set_yticklabels(llab if j == 0 else [])
        ax.set_xlabel(xl); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        tag(ax, "def"[j], -0.08 if j else -0.33)
        if j == 2:
            ax.text(ax.get_xlim()[1], yl[-1] - 0.6 + 0.5, "pooled (3)", fontsize=6, color=INK2, ha="right", va="center")
        if j == 1:
            hh, ll = ax.get_legend_handles_labels()
            fig.legend(hh, ll, frameon=False, loc="center", bbox_to_anchor=(0.55, 0.505), ncol=2, handletextpad=0.3, columnspacing=2.0)
    save(fig, "Figure3")


def fig4():
    rows = []
    for c in ORDER:
        b = pd.read_csv(os.path.join(RD, f"{c}__bound_all.csv"))
        r = b[b.quantity == "D [A]"].iloc[0]
        rows.append((c, r.estimate, r.lo, r.hi, int(r.pairs), int(r.patients)))
    fig = plt.figure(figsize=(170 * MM, 70 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.1, 0.9], wspace=1.05, left=0.115, right=0.985, top=0.9, bottom=0.2)
    ax = fig.add_subplot(gs[0])
    yy = np.arange(len(rows))[::-1]
    for k, (c, e, lo, hi, n, p) in enumerate(rows):
        ax.hlines(yy[k], lo, hi, color=INK, lw=0.9)
        ax.scatter([e], [yy[k]], s=16, color="#3f8f5a", ec="white", lw=0.5, zorder=3)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(yy); ax.set_yticklabels([f"{NAME[r[0]]} ({r[4]})" for r in rows], fontsize=6.2)
    ax.set_xlabel("Divergence $D_{\\mathrm{HP}}$, pre-FoG vs matched\nnon-FoG windows (1-4 s lead)"); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.2, 0.55); fig.text(0.005, 0.95, "a", fontsize=9, fontweight="bold")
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
    ax = fig.add_subplot(gs[1])
    ys = np.arange(len(src))[::-1]
    for k, (lab, e, lo, hi) in enumerate(src):
        ax.hlines(ys[k], lo, hi, color=INK, lw=0.8)
        ax.scatter([e], [ys[k]], s=12, color="#7a5cc2", ec="white", lw=0.5, zorder=3)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(ys); ax.set_yticklabels([s[0] for s in src], fontsize=6)
    ax.set_xlabel("Gain in $D_{\\mathrm{HP}}$ from the\nadded source"); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    fig.text(0.335, 0.95, "b", fontsize=9, fontweight="bold")
    S = pd.read_csv(os.path.join(RD, "ssl", "ssl_probe_results.csv"))
    meth = [("pair AUC, RF A + DET", "RF, window and\ndeterioration features"), ("pair AUC, MiniRocket + ridge", "MiniRocket"),
            ("pair AUC, SSL probe", "Self-supervised\nencoder"), ("pair AUC, random encoder probe", "Random-weight\nencoder")]
    ax = fig.add_subplot(gs[2])
    for c, off, cc in (("tdcsfog", 0.14, "#3f8f5a"), ("defog", -0.14, "#9a9a9a")):
        vals = [float(S[(S.cohort == c) & (S.quantity == q)].estimate.iloc[0]) for q, _ in meth]
        ym = np.arange(len(meth))[::-1] + off
        ax.scatter(vals, ym, s=16, color=cc, ec="white", lw=0.5, zorder=3, label=c)
    ax.axvline(0.5, color=INK2, lw=0.6)
    ax.set_yticks(np.arange(len(meth))[::-1]); ax.set_yticklabels([m[1] for m in meth], fontsize=6)
    ax.set_xlim(0.45, 0.70); ax.set_xlabel("Pair AUC,\nheld-out participants"); clean(ax, "x"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.86), handletextpad=0.2)
    fig.text(0.70, 0.95, "c", fontsize=9, fontweight="bold")
    save(fig, "Figure4")


for f in sys.argv[1:] or ["1", "2", "3", "4"]:
    {"1": fig1, "2": fig2, "3": fig3, "4": fig4}[f]()
    print("Figure", f, "done")
