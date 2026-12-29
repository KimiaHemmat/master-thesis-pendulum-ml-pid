"""Step 7: the eight result figures of thesis Chapter 5, drawn at their printed size.

Every figure is 367.0 TeX points wide (the thesis text width) and is included without
scaling, so the font sizes are the printed sizes. Values written next to points have 3
significant figures, rounded half-up. Reads the files of steps 1-5. Output: out/thesis/
<name>.pdf (8 figures) and out/thesis/derived.csv (differences, ratios, example RMSE).
"""
import os
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")                          # draw to files only
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from pendulum import P, CASES, NAMES, NOMINAL, SEED, STUDY, LEARNED, METHODS
from pendulum import one, pick, read_csv, write_csv

WIDTH = 367.0 / 72.27                          # text width of the thesis: TeX pt -> inch
TICK, LABEL, TITLE = 7.5, 8.5, 9.0             # printed font sizes [pt]
PRIMARY = P["bo"]["primary_seed"]
VARIANTS = [v["id"] for v in CASES["grid_variants"]]
SHIFTS = list(P["data"]["shifts"])
DERIVED = []                                   # rows of out/thesis/derived.csv

# Latin Modern Sans (the sans-serif face of the thesis font) from TeX Live, if present.
LM_DIR = "c:/texlive/2026/texmf-dist/fonts/opentype/public/lm/"
FONT = "DejaVu Sans"                           # matplotlib's own font as the fallback
if os.path.exists(LM_DIR + "lmsans10-regular.otf"):
    for name in ("lmsans10-regular.otf", "lmsans10-bold.otf"):
        font_manager.fontManager.addfont(LM_DIR + name)
    FONT = "Latin Modern Sans"

plt.rcParams.update({
    "font.family": FONT, "mathtext.fontset": "custom", "mathtext.rm": FONT,
    "mathtext.it": FONT, "font.size": TICK, "axes.labelsize": LABEL,
    "axes.titlesize": TITLE, "legend.fontsize": LABEL, "legend.frameon": False,
    "legend.handlelength": 2.2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.1, "lines.markersize": 4.0, "grid.color": "#DDDDDD",
    "grid.linewidth": 0.4, "figure.constrained_layout.use": True})  # all figures

# One colour, line and marker per series, the same in every figure (Okabe-Ito colours).
SKY, BLUE, GREY, BAND = "#56B4E9", "#0072B2", "#9A9A9A", "#EEEEEE"
STYLE = {
    "manual": ("#000000", "-", "o"), "bo": (BLUE, "--", "s"),
    "svr": (BLUE, "-", "s"), "mlp": ("#D55E00", "--", "^"),
    "ridge": ("#009E73", "-.", "D"), "forest": ("#CC79A7", (0, (6, 2)), "v"),
    "gpr": ("#E69F00", "-", "p"), "persistence": ("#000000", ":", "o"),
    "constant_velocity": ("#7F7F7F", (0, (3, 1, 1, 1, 1, 1)), "P")}
SHORT = dict(NAMES, persistence="Pers.", constant_velocity="CV")
SEED_MARK = {7: "s", 19: "^", 41: "D", 73: "v", 101: "p"}
DATA_MARK = {"nominal-11": "o", "nominal-23": "s", "nominal-37": "^"}
SHOWN = [("manual", "-", -0.2), ("bo", PRIMARY, 0.2)]   # design, BO seed, y offset

runs = read_csv("out/control_runs.csv")
summary = read_csv("out/control_summary.csv")
errors = read_csv("out/prediction_metrics.csv")
MANUAL = [one(summary, design="manual", bo_seed="-", variant=v) for v in VARIANTS]
os.makedirs("out/thesis", exist_ok=True)


def sig3(x):
    """Format a value with 3 significant figures, rounded half-up. Values below 0.01 are
    written as a x 10^b."""
    d = Decimal(repr(float(x)))
    if d == 0:
        return "0"
    q = d.quantize(Decimal(1).scaleb(d.adjusted() - 2), rounding=ROUND_HALF_UP)
    if abs(q) < Decimal("0.01"):
        text = f"${q.scaleb(-q.adjusted()):.2f}\\times10^{{{q.adjusted()}}}$"
    else:
        text = f"{q:.{max(0, 2 - q.adjusted())}f}"
    return text.replace("-", "\u2212")


def derive(figure, item, value):
    """Keep a number computed in this script for out/thesis/derived.csv."""
    DERIVED.append({"figure": figure, "item": item, "value": repr(float(value))})


def handle(color, ls="none", marker="none", fill=True, lw=None):
    """One legend entry: a line, a marker or both (lw=None: the rcParam line width)."""
    return Line2D([], [], color=color, ls=ls, marker=marker, linewidth=lw,
                  mfc=color if fill else "none")


def tag(ax, x, y, text, color="k", dx=0, dy=0, ha="left", va="center"):
    """Write text next to the data point (x, y), moved by (dx, dy) points."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, color=color)


def logx(ax, lim):
    """Logarithmic x axis between the limits lim, with vertical grid lines."""
    ax.set(xscale="log", xlim=lim)
    ax.grid(axis="x")


def label_row(ax, y, left, right, text, color):
    """Write a value label right of a row's items, or left of them when the right side
    is too close to the edge of a logarithmic axis."""
    lo, hi = ax.get_xlim()
    if (np.log10(right) - np.log10(lo)) / (np.log10(hi) - np.log10(lo)) < 0.72:
        tag(ax, right, y, text, color, dx=4)
    else:
        tag(ax, left, y, text, color, dx=-4, ha="right")


def test_rmse(dataset, method, target, kind="all", **fit):
    """Test RMSE of a one-step fit (nominal family); extra arguments pick the fit."""
    return one(errors, family="nominal_one_step", dataset=dataset, method=method,
               target=target, split="test", rollout_type=kind, **fit)["rmse"]


def spread_labels(ax, items):
    """Write labels at the right edge, at the height of their 1 s value, moved apart so
    that two labels are at least 8.5 pt apart on the panel as drawn at this moment (the
    figure x label added later makes the panels a little smaller: about 8 pt in the
    saved figure); a thin line joins a moved label."""
    lo, hi = np.log10(ax.get_ylim())
    gap = 8.5 / (ax.get_window_extent().height * 72 / ax.figure.dpi)
    items = sorted(items, key=lambda item: item[0])   # lowest first, ties keep order
    pos = [(np.log10(v) - lo) / (hi - lo) for v, _, _ in items]
    for k in range(1, len(pos)):               # push labels upward to keep the gap
        pos[k] = max(pos[k], pos[k - 1] + gap)
    shift = max(0.0, pos[-1] - 0.98)           # and keep the top one inside the panel
    pos = [p - shift for p in pos]
    for (value, text, color), p in zip(items, pos):
        ax.annotate(text, (2.0, value), xytext=(2.35, 10 ** (lo + p * (hi - lo))),
                    va="center", color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.5, shrinkA=3,
                                    shrinkB=1))


def save(fig, name):
    """Write out/thesis/<name>.pdf at its drawn size (no tight bounding box)."""
    for ax in fig.get_axes():
        ax.minorticks_off()
    fig.savefig(f"out/thesis/{name}.pdf")
    plt.close(fig)


# ---- Figure 5.1: the three saved controller trajectories -------------------------------
cases = [("nominal", "illustrative--nominal_near_upright", "Nominal start\n0.3 rad"),
         ("positive_pulse", "illustrative--disturbance_pulse",
          "Positive pulse\n+0.30 N m, 4\u20134.5 s"),
         ("negative_pulse", "grid--a00--w00--pulse_negative",
          "Negative pulse, grid case\n\u22120.6 rad, \u22120.4 rad/s")]
signals = [("e", "Angle error\n[rad]"), ("omega", "Velocity\n[rad/s]"),
           ("u", "Torque\n[N m]"), ("d", "Disturb.\n[N m]")]
bands = [P["metrics"]["angle_band"], P["metrics"]["omega_band"],
         P["plant"]["torque_limit"]]
fig, axes = plt.subplots(4, 3, sharex="col", figsize=(WIDTH, 13.0 / 2.54),
                         height_ratios=[1, 1, 1, 0.5])
for r, (_, ylabel) in enumerate(signals):
    axes[r, 1].sharey(axes[r, 0])              # nominal and pulse share y
    axes[r, 0].set_ylabel(ylabel)
    axes[r, 1].tick_params(labelleft=False)
for c, (stem, case_id, case_title) in enumerate(cases):
    ax_angle, ax_torque = axes[0, c], axes[2, c]   # the two rows that carry notes
    ax_angle.set_title(case_title)
    for k, (design, seed, _) in enumerate(SHOWN):
        color, dash, _ = STYLE[design]
        tr = np.genfromtxt(f"out/trajectories/{stem}_{design}.csv", delimiter=",",
                           names=True)
        tr["e"][1:][np.abs(np.diff(tr["e"])) > np.pi] = np.nan   # no line at a wrap
        for r, (signal, _) in enumerate(signals):  # u and d: held over each interval
            axes[r, c].plot(tr["t"], tr[signal], color=color, ls=dash,
                            drawstyle="steps-post" if signal in ("u", "d") else "default")
        run = one(runs, design=design, bo_seed=seed, case=case_id)
        if run["success"]:                         # settling time and effort labels
            note_y = 0.80 - 0.17 * k               # manual above BO-PID
            ax_angle.axvline(run["settling"], color=color, lw=0.7, ls=dash)
            ax_angle.text(0.97, note_y, f"settles {sig3(run['settling'])} s", ha="right",
                          color=color, transform=ax_angle.transAxes)
            ax_torque.text(0.97, note_y, f"effort {sig3(run['effort'])}", ha="right",
                           color=color, transform=ax_torque.transAxes)
        elif design == "manual":                   # both unsettled, identical values
            ax_angle.text(0.98, 0.98, "both unsettled", ha="right", va="top",
                          transform=ax_angle.transAxes)
            ax_torque.text(0.98, 0.98, f"effort {sig3(run['effort'])} (both), saturated",
                           ha="right", va="top", transform=ax_torque.transAxes)
# The guide lines come after all data: drawn before the data they would change the
# autoscaled y limit of the velocity row (upper limit 0.154 instead of 0.134).
for c in range(3):
    for r in range(4):
        ax = axes[r, c]
        if c > 0:                              # the pulse interval
            ax.axvspan(4.0, 4.5, color=BAND, lw=0, zorder=0)
        if r < 3:                              # rows with a band: angle, velocity, torque
            for level in (-bands[r], bands[r]):    # settling band, torque limit
                ax.axhline(level, color=GREY, lw=0.7, ls=":", zorder=0)
        if r < 2:                              # zero reference of angle and velocity
            ax.axhline(0, color=GREY, lw=0.5, zorder=0)
    axes[3, c].set(xlim=(0, 12), xticks=[0, 4, 8, 12], xlabel="Time [s]",
                   ylim=(-0.4, 0.4))
axes[2, 0].set_ylim(-6.5, 6.5)                 # torque rows of columns 1 and 2
axes[0, 2].set_ylim(-3.6, 5.2)                 # column 3: headroom for the two notes
axes[2, 2].set_ylim(-6.5, 9.5)
handles = [handle("k", "-"), handle(BLUE, "--"), handle(GREY, ":", lw=0.7),
           Patch(color=BAND, lw=0)]
fig.legend(handles, ["Manual PID", f"BO-PID (seed {PRIMARY})",
                     "settling band / torque limit", "pulse interval"],
           loc="outside upper center", ncol=2, columnspacing=1.5)
save(fig, "ctrl-cases")

# ---- Figure 5.2: the fixed grid, every case --------------------------------------------
# Per panel: the value, its x limits, and the x of the column of written case means
# (one decade right of the last tick, which lies beyond the unsettled cases).
grid_panels = [("rmse", (0.01, 360), 30.0, "Tracking RMSE $R$ [rad], logarithmic"),
               ("effort", (0.15, 37000), 3000.0, "Effort [(N m)\u00b2 s], logarithmic")]
GRID_HEAD = -1.6                               # y of the top edge: two header rows
GRID_MEAN_Y, GRID_NOTE_Y = -0.75, -1.15        # y of the "mean" header and of the notes
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(WIDTH, 8.6 / 2.54))
spread = np.linspace(-0.08, 0.08, 18)          # fixed vertical spread by start index
for ax, (key, lim, text_x, label) in zip(axes, grid_panels):
    logx(ax, lim)
    for i, v in enumerate(VARIANTS):
        for design, seed, dy in SHOWN:
            color, _, mark = STYLE[design]
            part = pick(runs, design=design, bo_seed=seed, group="grid", variant=v)
            ax.plot([r[key] for r in part], i + dy + spread, mark, color=color,
                    mfc="none", ms=3.2, mew=0.6)
            mean = one(summary, design=design, bo_seed=seed, variant=v)[key + "_mean"]
            ax.plot([mean, mean], [i + dy - 0.15, i + dy + 0.15], color=color, lw=1.4)
            ax.text(text_x, i + dy, sig3(mean), va="center", color=color)
    decades = [t for t in 10.0 ** np.arange(-2, 4) if lim[0] <= t <= text_x]
    ax.set(xticks=decades, xlabel=label)
    ax.text(text_x, GRID_MEAN_Y, "mean", va="center")
    ax.spines["bottom"].set_bounds(lim[0], decades[-1])
variant_labels = [f"{v.replace('_', ' ')}\n{s['successes']}/{s['cases']} settle"
                  for v, s in zip(VARIANTS, MANUAL)]
axes[0].set(yticks=range(len(VARIANTS)), yticklabels=variant_labels,
            ylim=(len(VARIANTS) - 0.5, GRID_HEAD))   # first variant at the top
for ax, note in zip(axes, ["Unsettled cases:\nidentical for both designs",
                           "No numerical failures"]):
    ax.text(0.02, GRID_NOTE_Y, note, va="center", transform=ax.get_yaxis_transform(),
            bbox=dict(fc="white", ec="none", pad=0.5))   # over the grid lines
handles = [handle("k", marker="o", fill=False), handle(BLUE, marker="s", fill=False),
           handle("k", "-", lw=1.4)]
fig.legend(handles, ["Manual PID", f"BO-PID (seed {PRIMARY})", "case mean"],
           loc="outside upper center", ncol=3)
save(fig, "ctrl-grid")

# ---- Figure 5.3: BO histories and the optimizer-seed sensitivity -----------------------
trials = read_csv("out/bo_trials.csv")
selection = read_csv("out/tables/bo_selection.csv")
seeds = P["bo"]["seeds"]
fig = plt.figure(figsize=(WIDTH, 12.6 / 2.54))
top, bottom = fig.subfigures(2, 1, height_ratios=[1.2, 1.3])
hist = top.subplots(1, len(seeds), sharey=True)
for ax, seed in zip(hist, seeds):
    history = pick(trials, seed=seed)
    j = np.array([t["J"] for t in history])
    n = np.arange(len(j))
    worst = [max(t["cost_train_positive"], t["cost_train_negative"],
                 t["cost_train_velocity"]) for t in history]
    low = np.array(worst) < P["bo"]["unsettled_penalty"]   # else an unsettled case
    ax.plot(n[low], j[low], ".", color=SKY, ms=3.5)
    ax.plot(n[~low], j[~low], ".", color=GREY, ms=3.5)
    ax.step(n, np.minimum.accumulate(j), where="post", color=BLUE)
    sel = one(selection, seed=seed)
    trial, cost = sel["trial"], sel["selected_J"]
    ax.axhline(sel["manual_J"], color="k", lw=0.7, ls=":")
    ax.plot(trial, cost, "s", color=BLUE, ms=4.5)
    left = trial < 10                              # keep the label inside the panel
    tag(ax, trial, cost, f"trial {trial}\n{sig3(cost)}", BLUE,
        dx=-2 if left else 0, dy=-5, ha="left" if left else "center", va="top")
    seed_title = f"seed {seed}" + ("\n(primary)" if seed == PRIMARY else "\n")
    ax.set(yscale="log", ylim=(1e-3, 300), yticks=[1e-2, 1, 1e2], xticks=[0, 20, 39],
           title=seed_title)
hist[0].set_ylabel("Objective $J$, logarithmic")
top.supxlabel("Trial number", fontsize=LABEL)
handles = [handle(SKY, marker="."), handle(GREY, marker="."), handle(BLUE, "-"),
           handle("k", ":"), handle(BLUE, marker="s")]
top.legend(handles, ["trial cost", "unsettled trial", "best so far",
                     "manual PID (trial 0)", "selected trial"],
           loc="outside upper center", ncol=3, handletextpad=0.3, columnspacing=1.2)
axes = bottom.subplots(1, 2, sharey=True)
for ax, key, unit in zip(axes, ["rmse_mean", "effort_mean"],
                         ["RMSE [rad]", "effort [(N m)\u00b2 s]"]):
    ax.axvline(0, color=GREY, lw=0.7, ls=":")
    for i, (v, manual) in enumerate(zip(VARIANTS, MANUAL)):
        deltas = {}
        for seed in seeds:
            d = one(summary, design="bo", bo_seed=seed, variant=v)[key] - manual[key]
            deltas[seed] = d
            derive("ctrl-bo", f"{key} BO seed {seed} minus manual, {v}", d)
            filled = seed == PRIMARY           # the primary seed is drawn on top
            ax.plot(d, i, SEED_MARK[seed], ms=4.0, mew=0.8, zorder=3 if filled else 2,
                    color=BLUE if filled else SKY, mfc=BLUE if filled else "none")
        tag(ax, max(deltas.values()), i, sig3(deltas[PRIMARY]), BLUE, dx=5)
    ax.set_xlabel(f"BO \u2212 manual, case-mean\n{unit}")
    ax.grid(axis="x")
axes[0].set(xlim=(0, 0.0095), xticks=[0, 0.003, 0.006, 0.009])
axes[1].set_xlim(-7, 0.5)
# the variant and its manual case means
variant_labels = [f"{v.replace('_', ' ')}\nmanual {sig3(s['rmse_mean'])}, "
                  f"{sig3(s['effort_mean'])}" for v, s in zip(VARIANTS, MANUAL)]
axes[0].set(yticks=range(len(VARIANTS)), yticklabels=variant_labels,
            ylim=(len(VARIANTS) - 0.5, -0.5))
handles = [handle(BLUE if s == PRIMARY else SKY, marker=SEED_MARK[s],
                  fill=s == PRIMARY) for s in seeds]
bottom.legend(handles, [f"seed {s}" for s in seeds], loc="outside lower center",
              ncol=5, handletextpad=0.2, columnspacing=1.0)
save(fig, "ctrl-bo")

# ---- Figure 5.4: main one-step errors, and random-torque vs PID rollouts ---------------
table = read_csv("out/tables/prediction.csv")
fig = plt.figure(figsize=(WIDTH, 10.6 / 2.54))
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 0.85])
bottom.suptitle("Random-torque (filled) vs PID (hollow) rollouts, 6,000 transitions "
                "each", fontsize=LABEL)
upper, lower = top.subplots(1, 2, sharey=True), bottom.subplots(1, 2, sharey=True)
rmse_targets = [("theta_next", "Circular angle RMSE [rad]", (1e-9, 3)),
                ("omega_next", "Velocity RMSE [rad/s]", (1e-7, 30))]
for c, (target, label, lim) in enumerate(rmse_targets):
    ax, ax2 = upper[c], lower[c]
    for a in (ax, ax2):
        logx(a, lim)
        a.set_xlabel(label + ", logarithmic")
    for i, m in enumerate(METHODS):
        color, _, mark = STYLE[m]
        values = [test_rmse(n, m, target) for n in NOMINAL]
        for k, n in enumerate(NOMINAL):
            ax.plot(values[k], i + (k - 1) * 0.22, DATA_MARK[n], color=color,
                    mfc="none", alpha=0.6, ms=3.5, mew=0.7)
        stats = one(table, method=NAMES[m], target=target)
        mean, sd = stats["mean_rmse"], stats["sample_sd"]
        ax.errorbar(mean, i, xerr=sd, fmt=mark, color=color, ms=4.5, capsize=2,
                    elinewidth=0.9)
        label_row(ax, i, min(values + [mean - sd]), max(values + [mean + sd]),
                  sig3(mean), color)
        split = []
        for kind in ("random", "pid"):
            v = np.mean([test_rmse(n, m, target, kind) for n in NOMINAL])
            derive("pred-one-step",
                   f"{m} {target} {kind}-rollout mean of 3 datasets", v)
            split.append(v)
        ax2.plot(split, [i, i], color=color, lw=0.7)
        ax2.plot(split[0], i, "^", color=color, ms=4.5)
        ax2.plot(split[1], i, "v", color=color, mfc="none", ms=4.5, mew=0.8)
for ax in (upper[0], lower[0]):
    ax.set(yticks=range(len(METHODS)), yticklabels=[SHORT[m] for m in METHODS],
           ylim=(len(METHODS) - 0.5, -0.5))
handles = [handle("k", marker=DATA_MARK[n], fill=False) for n in NOMINAL]
handles.append(handle("k", marker="s"))
top.legend(handles, ["dataset 11", "dataset 23", "dataset 37", "mean \u00b1 SD"],
           loc="outside upper center", ncol=4, handletextpad=0.2, columnspacing=1.0)
save(fig, "pred-one-step")

# ---- Figure 5.5: the example rollout fixed in advance, with errors ---------------------
ex = np.genfromtxt("out/example_predictions.csv", delimiter=",", names=True)
t = (ex["step"] + 1) * P["dt"]
fig, axes = plt.subplots(2, 2, sharex=True, figsize=(WIDTH, 10.0 / 2.54),
                         height_ratios=[1, 0.9])
pred_targets = [("theta_next", "Next angle [rad]", "|Error| [rad]", (1e-10, 1)),
                ("omega_next", "Next velocity [rad/s]", "|Error| [rad/s]", (1e-9, 3))]
for c, (target, label, res_label, lim) in enumerate(pred_targets):
    truth = ex["truth_" + target]
    axes[0, c].plot(t, truth, color="k", lw=1.4)
    for k, m in enumerate(METHODS):
        color, dash, mark = STYLE[m]
        pred = ex[f"{m}_{target}"]
        axes[0, c].plot(t, pred, color=color, ls=dash, lw=0.9, marker=mark,
                        markevery=50, ms=3.0, mfc="none")
        # thin lines; the markers, staggered per method, tell the series apart
        axes[1, c].plot(t, np.abs(pred - truth), color=color, ls=dash, lw=0.5,
                        alpha=0.85, marker=mark, markevery=(4 * k, 25), ms=3.0,
                        mfc="none", mew=0.7)
    axes[0, c].set_ylabel(label)
    decades = 10.0 ** np.arange(np.log10(lim[0]), 1, 3)   # every third decade up from lim
    axes[1, c].set(yscale="log", ylim=lim, yticks=decades,
                   ylabel=res_label + ", logarithmic",
                   xlabel="Time of the predicted state [s]")
names = []
for m in METHODS:                              # RMSE of each method on this one rollout
    rmse = []
    for target in ("theta_next", "omega_next"):
        res = ex[f"{m}_{target}"] - ex["truth_" + target]
        rmse.append(np.sqrt(np.mean(res**2)))
        derive("pred-example", f"{m} {target} RMSE on rollout 16", rmse[-1])
    names.append(f"{SHORT[m]}: {sig3(rmse[0])} rad, {sig3(rmse[1])} rad/s")
handles = [handle("k", "-", lw=1.4)]           # then one hollow entry per method
for m in METHODS:
    color, dash, mark = STYLE[m]
    handles.append(handle(color, dash, mark, fill=False))
fig.legend(handles, ["recorded next state"] + names, loc="outside lower center",
           ncol=2, fontsize=TICK, title="RMSE on this rollout (angle, velocity)",
           title_fontsize=LABEL)
save(fig, "pred-example")

# ---- Figure 5.6: replay errors at 0.2, 0.5 and 1 s -------------------------------------
replay = read_csv("out/replay_metrics.csv")
horizons = P["prediction"]["replay_horizons"]
horizon_names = [f"{h * P['dt']:g} s" for h in horizons]
fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 13.0 / 2.54), height_ratios=[1, 1, 0.75])
metrics = [("theta_next", "Circular angle\nRMSE [rad]"),
           ("omega_next", "Velocity\nRMSE [rad/s]"),
           ("theta_next_raw", "Raw angle\nRMSE [rad]")]
for c, (scope, scope_title) in enumerate((("all_steps", "All steps"),
                                          ("terminal", "Terminal step"))):
    axes[0, c].set_title(scope_title)
    for r, (target, label) in enumerate(metrics):
        ax = axes[r, c]
        ax.set(yscale="log", ylim=(1e-7, 30), xlim=(-0.3, 5.0), xticks=range(3),
               xticklabels=horizon_names)
        if c == 0:
            ax.set_ylabel(label)
        ax.spines["bottom"].set_bounds(0, 2)
        ax.grid(axis="y")
        items = []
        for m in METHODS:
            color, dash, mark = STYLE[m]
            means, sds = [], []
            for k, h in enumerate(horizons):
                part = pick(replay, method=m, scope=scope, target=target, horizon=h)
                vals = [x["rmse"] for x in part]
                means.append(np.mean(vals))
                sds.append(np.std(vals, ddof=1))
                ax.plot([k] * len(vals), vals, mark, color=color, mfc="none",
                        alpha=0.45, ms=2.8, mew=0.6)
            means, sds = np.array(means), np.array(sds)
            # the lower half of the bar is left out when mean - SD <= 0
            low = np.where(means - sds > 0, sds, 0.0)
            ax.errorbar(range(3), means, yerr=[low, sds], color=color, ls=dash,
                        marker=mark, ms=3.8, capsize=1.5, elinewidth=0.7)
            items.append((means[-1], f"{SHORT[m]} {sig3(means[-1])}", color))
        # The gap between labels is set in points, so the panel size must be known: draw
        # the figure first. The x label added below makes the panels a little smaller
        # (the gap is about 8 pt in the saved figure); the order is kept so that the
        # labels stay where they were.
        fig.canvas.draw()
        spread_labels(ax, items)
fig.supxlabel("Replay horizon (values written at 1 s)", fontsize=LABEL)
save(fig, "pred-replay")

# ---- Figure 5.7: parameter shifts, both targets, and the MLP / SVR ratio ---------------
fig, axes = plt.subplots(len(SHIFTS), 3, figsize=(WIDTH, 13.0 / 2.54),
                         width_ratios=[1, 1, 0.62])
shift_targets = [("theta_next", "Angle RMSE [rad]", (5e-6, 0.3)),
                 ("omega_next", "Velocity RMSE [rad/s]", (8e-4, 0.4))]
method_names = [SHORT[m] for m in METHODS]
fit_names = [n.removeprefix("nominal-") for n in NOMINAL]    # "11", "23", "37"
for s, shift in enumerate(SHIFTS):
    change = P["data"]["shifts"][shift]
    (value,) = change.values()                 # each shift changes one parameter
    unit = " kg" if "mass" in change else " N m s/rad"
    ylabel = f"{shift.replace('_', ' ')}\n({value:g}{unit})"
    shift_rows = pick(errors, family="parameter_shift", dataset="shift-" + shift)
    for c, (target, label, lim) in enumerate(shift_targets):
        ax = axes[s, c]
        logx(ax, lim)
        ax.set(yticks=range(len(METHODS)), yticklabels=method_names,
               ylim=(len(METHODS) - 0.5, -0.5), xlabel=label + ",\nlogarithmic",
               ylabel=ylabel)
        ax.label_outer()                       # axis labels on the outer panels only
        for i, m in enumerate(METHODS):
            color, _, mark = STYLE[m]
            if m in LEARNED:
                for k, n in enumerate(NOMINAL):
                    v = one(shift_rows, method=m, target=target, fit_dataset=n)["rmse"]
                    ax.plot(v, i + (k - 1) * 0.25, DATA_MARK[n], color=color,
                            mfc="none", ms=3.6, mew=0.8)
            else:
                ax.plot(one(shift_rows, method=m, target=target)["rmse"], i, mark,
                        color=color, ms=4.0)
    ax = axes[s, 2]                            # MLP / SVR ratio of each fit dataset
    ax.set(xscale="log", xlim=(0.4, 30), xticks=[1, 10], xticklabels=["1", "10"])
    ax.set(ylim=(2.6, -0.8), yticks=range(3), yticklabels=fit_names)
    ax.axvline(1.0, color=GREY, lw=0.7, ls=":")
    for k, n in enumerate(NOMINAL):
        for target, filled in (("theta_next", True), ("omega_next", False)):
            part = pick(shift_rows, target=target, fit_dataset=n)
            ratio = one(part, method="mlp")["rmse"] / one(part, method="svr")["rmse"]
            derive("pred-shift", f"MLP/SVR {target} {shift} fitted on {n}", ratio)
            ax.plot(ratio, k, DATA_MARK[n], color="k", ms=4.0, mew=0.8,
                    mfc="k" if filled else "none")
            if not filled:
                tag(ax, ratio, k, sig3(ratio), dy=4, ha="center", va="bottom")
    if s == len(SHIFTS) - 1:
        ax.set_xlabel("MLP / SVR,\nlogarithmic")
    else:
        ax.tick_params(labelbottom=False)
    if s == 0:
        ax.set_title("filled: angle\nhollow: velocity", fontsize=TICK)
handles = [handle("k", marker=DATA_MARK[n], fill=False) for n in NOMINAL]
handles.append(handle("k", marker="o"))
fig.legend(handles, ["fitted on 11", "fitted on 23", "fitted on 37",
                     "baseline (once)"], loc="outside upper center", ncol=4,
           handletextpad=0.2, columnspacing=1.0)
save(fig, "pred-shift")

# ---- Figure 5.8: data budget, fitting seeds and the 750-row comparison -----------------
key_of = {name: m for m, name in NAMES.items()}
table_rows = [("MLP data budget", None, None)]   # (row name, series key, table row)
for b in read_csv("out/tables/budget.csv"):
    table_rows.append((f"MLP {b['fit_rows']:,} rows", "mlp", b))
table_rows.append(("Fitting seeds, 4,000 rows", None, None))
for f in read_csv("out/tables/fit_seeds.csv"):
    table_rows.append((f"{f['method']} seed {f['fit_seed']}", key_of[f["method"]], f))
n_ref = len(table_rows)                          # rows of the first two groups
table_rows.append(("750-row refits", None, None))
for g in read_csv("out/tables/gpr.csv"):
    table_rows.append((SHORT[key_of[g["method"]]], key_of[g["method"]], g))
rmse_panels = [("angle_rmse", "theta_next", (1e-9, 3), "Circular angle RMSE [rad]"),
               ("velocity_rmse", "omega_next", (1e-8, 30), "Velocity RMSE [rad/s]")]
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(WIDTH, 9.4 / 2.54))
for ax, (col, target, lim, label) in zip(axes, rmse_panels):
    logx(ax, lim)
    ax.set_xlabel(label + ", logarithmic")
    svr = test_rmse(STUDY, "svr", target, fit_seed=SEED, scope="main")
    ax.plot([svr, svr], [-0.5, n_ref - 0.5], color=BLUE, lw=0.7, ls=":")
    tag(ax, svr, -0.5, f"seed-11 main SVR\n{sig3(svr)}", BLUE, dx=3, dy=1, va="top")
    for i, (_, series, record) in enumerate(table_rows):
        if series is None:                     # a group heading
            ax.axhline(i - 0.5, color="#BBBBBB", lw=0.5)
        else:
            color, _, mark = STYLE[series]
            ax.plot(record[col], i, mark, color=color, ms=4.2)
            label_row(ax, i, record[col], record[col], sig3(record[col]), color)
axes[0].set(yticks=range(len(table_rows)), ylim=(len(table_rows) - 0.5, -0.5),
            yticklabels=[entry[0] for entry in table_rows])
for text, entry in zip(axes[0].get_yticklabels(), table_rows):
    if entry[1] is None:                       # headings in bold
        text.set_fontweight("bold")
save(fig, "pred-diagnostics")

write_csv("out/thesis/derived.csv", DERIVED)
print("8 figures written to out/thesis/")
