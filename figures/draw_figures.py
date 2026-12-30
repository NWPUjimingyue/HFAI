"""Draw Figs. 3-5 of the manuscript from the raw results.

Usage: python figures/draw_figures.py [output_folder]     (needs matplotlib and a LaTeX installation)
Reads results/theory.pkl, results/main.pkl, results/ais.pkl and the tracks of a software-in-the-loop
flight in results/sitl_tracks.json; writes fig_translation.pdf, fig_planning.pdf, fig_field.pdf and
figure_data.json (the plotted values).
"""
import json, os, sys, pickle
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FixedLocator, NullFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from analysis.stats import load, km                    # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures")
mpl.rcParams.update({
    "text.usetex": True, "font.family": "serif", "text.latex.preamble": r"\usepackage{amsmath}\usepackage{txfonts}",
    "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.linewidth": .6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
    "xtick.major.width": .5, "ytick.major.width": .5, "xtick.minor.width": .4, "ytick.minor.width": .4,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "k", "legend.framealpha": 1,
    "legend.borderpad": .35, "legend.handlelength": 1.8, "legend.handletextpad": .5, "legend.labelspacing": .25,
    "legend.columnspacing": 1.1, "patch.linewidth": .5, "lines.linewidth": 1.0, "lines.markersize": 3.8,
    "lines.dash_capstyle": "butt", "axes.unicode_minus": False, "savefig.bbox": None})

BLUE, RUST, GREY, BLACK = "#1B3F7A", "#B0431E", "#7A7A7A", "#000000"
LINE = {"Ship": (GREY, (0, (1, 1.3)), "x", GREY), "MS": (GREY, (0, (5, 1.6)), "v", "w"),
        "IG-SM": (BLACK, (0, (3, 1.2, 1, 1.2)), "^", "w"), "HomFI": (RUST, "-", "s", RUST),
        "CEN": (BLACK, "-", "D", "w"), "HFAI": (BLUE, "-", "o", BLUE)}
NAME = {"Ship": "Ship only"}

# layout: two square panels of equal size span the text width, mirrored margins
TW = 522.0 / 72                  # text width of the two-column page (in)
LM, GAP, RM = .62, .62, .04      # left margin, gap between the panels, right margin (in)
PS = (TW - LM - GAP - RM) / 2    # side of every panel
BOT, TOP = .56, .44              # bottom margin (axis label and panel letter), legend band above the panels
XL, YL = .19, .30                # offsets of the axis labels from the axes (in)


def panels():
    ht = BOT + PS + TOP
    fig = plt.figure(figsize=(TW, ht))
    axes = [fig.add_axes([x / TW, BOT / ht, PS / TW, PS / ht]) for x in (LM, LM + PS + GAP)]
    return fig, axes


def legend_above(ax, handles, labels, ncol):
    """Framed legend centred in the band above a panel."""
    return ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=ncol, borderaxespad=0)


def finish(fig, axes, name, yl=YL):
    for ax, s in zip(axes, "ab"):
        w = ax.get_position().width * fig.get_figwidth()
        h = ax.get_position().height * fig.get_figheight()
        ax.xaxis.set_label_coords(.5, -XL / h)
        ax.annotate(f"({s})", (.5, 0), (0, -27.5), xycoords="axes fraction", textcoords="offset points",
                    ha="center", va="top", fontsize=8.5)
        if ax.get_ylabel():
            ax.yaxis.set_label_coords(-yl / w, .5)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


def prange(ax, y, b, col, ms=3.4):
    """Median (marker) with the 5th and 95th percentiles as error bars."""
    m = b["median"]
    ax.errorbar(m, y, xerr=[[m - b["p5"]], [b["p95"] - m]], fmt="o", color=col, mfc=col, ms=ms, mew=.6,
                elinewidth=.8, capsize=2.4, capthick=.8, zorder=3)


def pkey(ax):
    return ax.errorbar([np.nan], [np.nan], xerr=[[1], [1]], fmt="none", ecolor="k", elinewidth=.8, capsize=2.4, capthick=.8)


def summary(v):
    v = np.asarray(v, float)
    return dict(p5=float(np.percentile(v, 5)), median=float(np.median(v)), p95=float(np.percentile(v, 95)),
                max=float(v.max()), mean=float(v.mean()))


def num(v):
    return [f"${x:g}$" for x in v]


DATA = {}

# ---------------- Fig. 3: likelihood translation ----------------
T = load("theory")
rows, _ = T["fig3a"]
names = ["omega", "omega_ack", "omega_noack", "w0", "w1"]
lab = [r"$\omega_t$", r"$\omega_t$, ack.", r"$\omega_t$, no ack.", r"$w\equiv0$", r"$w\equiv1$"]
S3 = {n: summary(np.log10(np.maximum(rows[n], 1e-18))) for n in names}
DATA["fig3a_log10_deviation"] = S3
fig, (a, b) = panels()
for j, n in enumerate(names):
    col = BLUE if j < 2 else RUST
    prange(a, 4 - j, S3[n], col); a.plot(S3[n]["max"], 4 - j, "x", color=col, ms=3.8, mew=.8, zorder=4)
eps = np.log10(np.finfo(float).eps)
a.axvline(eps, color="k", lw=.6, ls=(0, (1, 1.5)), zorder=0)
lo = min(-17.5, min(S3[n]["p5"] for n in names) - .8)
a.set(xlim=(lo, 1), ylim=(-.6, 4.6), xlabel="Deviation from joint filter")
a.set_yticks(range(4, -1, -1), lab, fontsize=8); a.tick_params(axis="y", which="both", length=0, pad=2.5)
a.set_xticks([-15, -10, -5, 0], ["$10^{-15}$", "$10^{-10}$", "$10^{-5}$", "$1$"])
legend_above(a, [Line2D([], [], color="k", marker="o", ls="", ms=3.4), Line2D([], [], color="k", marker="x", ls="", ms=3.8, mew=.8),
                 pkey(a), Line2D([], [], color="k", lw=.6, ls=(0, (1, 1.5)))],
             ["Median", "Maximum", r"5th--95th percentile", "Machine precision"], 2)
pts, _ = T["fig3b"]
bins = np.geomspace(2e-3, 1, 26)
D3b = {}
for key, mk, col, fc in (("towards0", "s", RUST, RUST), ("towards1", "^", BLUE, "w")):
    th, kl_ = pts[key].T
    m = (th < 1) & (kl_ > 0)
    xs, ys = [], []
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        s = m & (th >= lo_) & (th < hi_)
        if s.any():
            i = np.argmax(kl_ * s)
            xs.append(th[i]); ys.append(kl_[i])
    D3b[key] = np.c_[xs, ys].tolist()
    b.loglog(xs, ys, mk, color=col, mfc=fc, mew=.7, ms=3.2 if mk == "s" else 3.6)
th = np.geomspace(1e-3, .93, 200)
b.loglog(th, th ** 2 / (1 - th) ** 2, "k-")
DATA["fig3b_max_per_bin"] = D3b
yy = np.concatenate([np.array(v)[:, 1] for v in D3b.values()])
b.set(xlim=(1e-3, 1.6), ylim=(10 ** np.floor(np.log10(yy.min()) - .3), 1e2), xlabel=r"Relative weight error $\theta$",
      ylabel="Excess log-loss (nats)")
b.set_xticks([1e-3, 1e-2, 1e-1, 1], ["$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "$1$"])
legend_above(b, [Line2D([], [], color=RUST, marker="s", ls="", ms=3.2), Line2D([], [], color=BLUE, marker="^", mfc="w", mew=.7, ls="", ms=3.6),
                 Line2D([], [], color="k")], ["Towards $w=0$", "Towards $w=1$", r"Bound $\theta^2/(1-\theta)^2$"], 2)
finish(fig, (a, b), "fig_translation")

# ---------------- Fig. 4: planning ----------------
R = load("main")
order = ("HFAI", "CEN", "IG-SM", "HomFI", "MS", "Ship")
fig, (a, b) = panels()
D4 = {}
for k, n in enumerate(order[::-1]):
    col, ls, mk, fc = LINE[n]
    runs = R[("main", n)]
    c = km([x for s in sorted(runs)[:40] for x in runs[s]["km"]])
    x = np.r_[c[:, 0], 60.]; y = np.r_[c[:, 1], c[-1, 1]]
    D4[n] = np.c_[x, y].tolist()
    lw = 1.3 if n == "HFAI" else .9
    a.step(x, y, where="post", color=col, ls=ls, lw=lw, zorder=4 if n == "HFAI" else 3)
    tm = np.arange(5 + 1.2 * order.index(n), 56, 10)
    a.plot(tm, [y[np.searchsorted(x, t, side="right") - 1] for t in tm], ls="", marker=mk, color=col, mfc=fc, mew=.7, ms=3.6, zorder=5)
DATA["fig4a_km"] = D4
legend_above(a, [Line2D([], [], color=LINE[n][0], ls=LINE[n][1], marker=LINE[n][2], mfc=LINE[n][3], mew=.7, ms=3.6,
                        lw=1.3 if n == "HFAI" else .9) for n in order], [NAME.get(n, n) for n in order], 3)
a.set(xlim=(0, 60), ylim=(0, 1.04), xlabel="Time since appearance (min)", ylabel="Share identified")
a.xaxis.set_major_locator(MultipleLocator(20)); a.xaxis.set_minor_locator(MultipleLocator(10))
a.set_yticks(np.arange(0, 1.01, .2), num([0, .2, .4, .6, .8, 1]))
fv = T["footprint_values"]
DATA["fig4b"] = {k: v.tolist() for k, v in fv.items()}
for n, lb, mk, col, fc in (("empty", "Believed empty", "o", GREY, "w"), ("known", "Known category", "s", RUST, RUST),
                           ("uncertain", "Uncertain category", "^", BLUE, "w")):
    b.plot(*fv[n].T, mk, color=col, mfc=fc, ms=2.8 if mk == "s" else 3.2, mew=.6, label=lb)
xmax = max(v[:, 0].max() for v in fv.values()); ymax = max(v[:, 1].max() for v in fv.values())
b.set(xlim=(0, 1.08 * xmax), ylim=(-.04 * ymax, 1.08 * ymax), xlabel="Ship-relevant value $I(s;o)$ (nats)",
      ylabel=r"Nuisance value $I(z;o\,|\,s)$ (nats)")
b.yaxis.set_major_locator(MultipleLocator(1))
legend_above(b, *b.get_legend_handles_labels(), 2)
finish(fig, (a, b), "fig_planning")

# ---------------- Fig. 5: AIS-driven world and software in the loop ----------------
if not os.path.exists(os.path.join(ROOT, "results", "ais.pkl")):
    json.dump(DATA, open(os.path.join(OUT, "figure_data.json"), "w"), indent=0)
    sys.exit("results/ais.pkl not found (run experiments/run.py ais): Fig. 5 skipped")
A = load("ais")
meths = ["Ship", "MS", "IG-SM", "HomFI", "DEC", "CEN", "TRK-A", "HFAI"]
S5 = {m: summary([r["LLint"] for r in A[("ais", m)].values()]) for m in meths}
DATA["fig5a"] = S5
fig, (a, b) = panels()
for j, m in enumerate(meths):
    col = BLUE if m == "HFAI" else BLACK
    prange(a, len(meths) - 1 - j, S5[m], col)
    a.plot(S5[m]["mean"], len(meths) - 1 - j, "D", color=col, mfc="w", ms=3.2, mew=.7, zorder=4)
a.axvline(S5["HFAI"]["mean"], color=BLUE, lw=.6, ls=(0, (1, 1.5)), zorder=0)
lo = min(S5[m]["p5"] for m in meths); hi = max(S5[m]["p95"] for m in meths)
a.set(xlim=(lo - .08 * (hi - lo), hi + .08 * (hi - lo)), ylim=(-.6, len(meths) - .4), xlabel=r"Log-loss $\mathrm{LL}_{\mathrm{int}}$ (nats)")
a.set_yticks(range(len(meths) - 1, -1, -1), [NAME.get(m, m) for m in meths], fontsize=8)
a.tick_params(axis="y", which="both", length=0, pad=2.5)
a.xaxis.set_major_locator(MultipleLocator(.5))
legend_above(a, [Line2D([], [], color="k", marker="o", ls="", ms=3.4), Line2D([], [], color="k", marker="D", mfc="w", ls="", ms=3.2, mew=.7),
                 pkey(a), Line2D([], [], color=BLUE, lw=.6, ls=(0, (1, 1.5)))],
             ["Median", "Mean", r"5th--95th percentile", "Mean of HFAI"], 2)
sitl = os.path.join(ROOT, "results", "sitl_tracks.json")
if os.path.exists(sitl):
    F = json.load(open(sitl))
    DATA["fig5b"] = F
    for g in np.arange(1.5, 9, 1.5):
        b.axhline(g, color=".65", lw=.35, zorder=0); b.axvline(g, color=".65", lw=.35, zorder=0)
    ST = (("uav", "UAV", BLUE, "o", 3.6, "-"), ("merchant", "Merchant", GREY, "s", 3.2, (0, (3, 1.2))),
          ("suspicious", "Suspicious craft", RUST, "D", 3.2, (0, (3, 1.2))), ("air", "Aircraft", BLACK, "^", 3.8, (0, (3, 1.2))))
    for n, lb, col, mk, ms, ls in ST:
        for tr in F.get(n, []):
            tr = np.array(tr)
            b.plot(tr[:, 0], tr[:, 1], color=col, lw=.8, ls=ls)
            b.plot(tr[-1, 0], tr[-1, 1], mk, color=col, ms=ms, mew=.5, zorder=6)
    b.plot(*F["ship"], "*", color="k", ms=7, mew=.4, zorder=6)
    b.set(xlim=(-.4, 9.4), ylim=(-.4, 9.4), xlabel="East (km)", ylabel="North (km)")
    b.set_xticks([0, 3, 6, 9]); b.set_yticks([0, 3, 6, 9])
    hl = [Line2D([], [], color=col, lw=.8, ls=ls, marker=mk, ms=ms, mew=.5) for _, _, col, mk, ms, ls in ST]
    hl += [Line2D([], [], color="k", marker="*", ls="", ms=7, mew=.4), Line2D([], [], color=".65", lw=.6)]
    legend_above(b, hl, [x[1] for x in ST] + ["Ship", "Coarse cell"], 3)
finish(fig, (a, b), "fig_field", yl=.21)
json.dump(DATA, open(os.path.join(OUT, "figure_data.json"), "w"), indent=0)
