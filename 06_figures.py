"""Step 6: overview figures of the results in out/figures/, plain matplotlib.

The thesis figures are drawn by 07_thesis_figures.py.
Each figure is saved as out/figures/<name>.png. Series that belong side by side are
shifted by small x offsets so that they do not overlap.
"""
import os

import matplotlib
matplotlib.use("Agg")                          # draw to files only
import matplotlib.pyplot as plt
import numpy as np

from pendulum import P, CASES, NAMES, NOMINAL, SEED, STUDY, LEARNED, BASELINES, METHODS
from pendulum import TARGETS, one, pick, read_csv

PRIMARY = P["bo"]["primary_seed"]
M = P["models"]
VARIANTS = [v["id"] for v in CASES["grid_variants"]]
ANGLE = "Circular angle error RMSE [rad]"
VELOCITY = "Velocity error RMSE [rad/s]"
# Controller designs drawn in the figures: (design, bo_seed, label, x offset).
SHOWN = [("manual", "-", "Manual PID", -0.13),
         ("bo", PRIMARY, f"BO-PID ({PRIMARY})", 0.13)]

runs = read_csv("out/control_runs.csv")
summary = read_csv("out/control_summary.csv")
trials = read_csv("out/bo_trials.csv")
errors = read_csv("out/prediction_metrics.csv")
replay = read_csv("out/replay_metrics.csv")
fits = read_csv("out/fits.csv")
os.makedirs("out/figures", exist_ok=True)


def new_figure(n_panels):
    fig, axes = plt.subplots(n_panels, 1, figsize=(8, 2.6 * n_panels), squeeze=False)
    return fig, axes[:, 0]


def save(fig, axes, name, ylabels, xlabel, xticks=None):
    """Label the panels and save out/figures/<name>.png."""
    for ax, label in zip(axes, ylabels):
        ax.set_ylabel(label)
        ax.legend(fontsize=7)
        if xticks:
            ax.set_xticks(range(len(xticks)), xticks)
    axes[-1].set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(f"out/figures/{name}.png", dpi=120)
    plt.close(fig)


def rmse(family, dataset, method, target, split="test", **fit):
    """RMSE of one case on all rollouts. Extra arguments pick the fit."""
    row = one(errors, family=family, dataset=dataset, method=method, target=target,
              split=split, rollout_type="all", **fit)
    return row["rmse"]


# Controller trajectories: error and velocity at every sample; torque and disturbance
# are held constant over each sample interval.
for name, case in (("ctrl-nominal-response", "nominal"),
                   ("ctrl-positive-pulse", "positive_pulse"),
                   ("ctrl-negative-pulse", "negative_pulse")):
    fig, axes = new_figure(4)
    for design, bo_seed, label, shift in SHOWN:
        path = f"out/trajectories/{case}_{design}.csv"
        traj = np.genfromtxt(path, delimiter=",", names=True)
        axes[0].plot(traj["t"], traj["e"], label=label)
        axes[1].plot(traj["t"], traj["omega"], label=label)
        axes[2].step(traj["t"], traj["u"], where="post", label=label)
        axes[3].step(traj["t"], traj["d"], where="post", label=label)
    save(fig, axes, name, ["Wrapped angle error [rad]", "Angular velocity [rad/s]",
                           "Actuator torque [N m]", "Disturbance [N m]"], "Time [s]")

# RMSE and effort of every grid case, and the outcome counts per variant.
fig, axes = new_figure(2)
for design, bo_seed, label, shift in SHOWN:
    grid = pick(runs, design=design, bo_seed=bo_seed, group="grid")
    x = [VARIANTS.index(r["variant"]) + shift for r in grid]
    axes[0].plot(x, [r["rmse"] for r in grid], "o", label=label)
    axes[1].plot(x, [r["effort"] for r in grid], "o", label=label)
save(fig, axes, "ctrl-grid-error-effort", ["Tracking RMSE [rad]", "Effort [(N m)^2 s]"],
     "Fixed local variant", VARIANTS)
fig, axes = new_figure(3)
for design, bo_seed, label, shift in SHOWN:
    rows = pick(summary, design=design, bo_seed=bo_seed)
    x = [j + shift for j in range(len(rows))]
    axes[0].plot(x, [r["successes"] / r["cases"] for r in rows], "o", label=label)
    finite_failures = []
    for r in rows:
        finite_failures.append(r["cases"] - r["successes"] - r["numerical_failures"])
    axes[1].plot(x, finite_failures, "o", label=label)
    axes[2].plot(x, [r["numerical_failures"] for r in rows], "o", label=label)
save(fig, axes, "ctrl-grid-outcomes",
     ["Task success fraction", "Finite task failures [cases]",
      "Numerical failures [cases]"], "Fixed local variant", VARIANTS)

# Cost of every BO trial and the best so far (one panel per seed).
# The five BO designs on each grid variant.
fig, axes = new_figure(len(P["bo"]["seeds"]))
for ax, seed in zip(axes, P["bo"]["seeds"]):
    cost = [t["J"] for t in pick(trials, seed=seed)]
    ax.plot(range(len(cost)), cost, ".", label="Trial cost")
    ax.plot(range(len(cost)), np.minimum.accumulate(cost), label="Best complete so far")
save(fig, axes, "ctrl-bo-history", [f"J, seed {s}" for s in P["bo"]["seeds"]],
     "Trial number")
fig, axes = new_figure(2)
for variant in VARIANTS:
    rows = pick(summary, design="bo", variant=variant)
    seeds = [r["bo_seed"] for r in rows]
    label = variant.replace("_", " ")
    axes[0].plot(seeds, [r["rmse_mean"] for r in rows], "o-", label=label)
    axes[1].plot(seeds, [r["effort_mean"] for r in rows], "o-", label=label)
save(fig, axes, "ctrl-search-sensitivity",
     ["Case-mean tracking RMSE [rad]", "Case-mean effort [(N m)^2 s]"],
     "Optimizer seed")

# One-step test error of each method on the three nominal datasets, and the
# mean with the sample SD over the datasets.
fig, axes = new_figure(2)
for ax, target in zip(axes, TARGETS):
    scores = []
    for name in NOMINAL:
        scores.append([rmse("nominal_one_step", name, m, target) for m in METHODS])
    scores = np.array(scores)
    for k, name in enumerate(NOMINAL):
        x = np.arange(len(METHODS)) + (-0.09, 0.0, 0.09)[k]
        ax.plot(x, scores[k], "o", label="Dataset " + name[len("nominal-"):])
    ax.errorbar(range(len(METHODS)), scores.mean(axis=0), yerr=scores.std(axis=0, ddof=1),
                fmt="o", label="Mean / dataset SD")
save(fig, axes, "pred-heldout-physical", [ANGLE, VELOCITY], "Predictor",
     [NAMES[m] for m in METHODS])

# True and predicted next state on one random-torque test rollout of nominal-11.
ex = np.genfromtxt("out/example_predictions.csv", delimiter=",", names=True)
t_next = (ex["step"] + 1) * P["dt"]
fig, axes = new_figure(2)
for ax, target in zip(axes, TARGETS):
    ax.plot(t_next, ex["truth_" + target], label="Truth")
    for method in METHODS:
        ax.plot(t_next, ex[method + "_" + target], label=NAMES[method])
save(fig, axes, "pred-example-test-random",
     ["Unwrapped next angle [rad]", "Next velocity [rad/s]"], "Next-state time [s]")

# Replay RMSE at 0.2, 0.5 and 1 s, mean and SD over the three datasets.
horizons = P["prediction"]["replay_horizons"]
for scope in ("all_steps", "terminal"):
    fig, axes = new_figure(3)
    for ax, target in zip(axes, TARGETS + ["theta_next_raw"]):
        for method in METHODS:
            values = []                        # [horizon][dataset]
            for h in horizons:
                part = pick(replay, method=method, scope=scope, target=target, horizon=h)
                values.append([r["rmse"] for r in part])
            ax.errorbar([h * P["dt"] for h in horizons], np.mean(values, axis=1),
                        yerr=np.std(values, axis=1, ddof=1), fmt="o-",
                        label=NAMES[method])
    save(fig, axes, f"pred-replay-{scope}",
         [ANGLE, VELOCITY, "Raw angle error RMSE [rad]"], "Replay horizon [s]")

# Velocity RMSE on each shifted dataset, per nominal fit dataset.
shifts = list(P["data"]["shifts"])
fig, axes = new_figure(len(shifts))
for ax, variant in zip(axes, shifts):
    for k, name in enumerate(NOMINAL):
        y = []
        for method in LEARNED:
            y.append(rmse("parameter_shift", "shift-" + variant, method, "omega_next",
                          split="evaluation_only", fit_dataset=name))
        ax.plot(np.arange(len(LEARNED)) + (-0.1, 0.0, 0.1)[k], y, "o",
                label="Nominal fit data " + name[len("nominal-"):])
    y = []
    for method in BASELINES:
        y.append(rmse("parameter_shift", "shift-" + variant, method, "omega_next",
                      split="evaluation_only"))
    ax.plot([4, 5], y, "o", label="Baseline once")
save(fig, axes, "pred-shift-omega_next", [f"RMSE [rad/s], {v}" for v in shifts],
     "Predictor", [NAMES[m] for m in METHODS])

# MLP with 4,000 and with 14,000 fitting rows.
fig, axes = new_figure(2)
labels = []
for scope in ("main", "all"):
    fit = one(fits, dataset=STUDY, method="mlp", fit_seed=SEED, scope=scope)
    labels.append(f"{fit['fit_rows']:,} rows")
for ax, target in zip(axes, TARGETS):
    y = [rmse("data_budget", STUDY, "mlp", target, scope=s) for s in ("main", "all")]
    ax.plot([0, 1], y, "o", label="MLP")
save(fig, axes, "pred-data-budget", [ANGLE, VELOCITY], "Fitting budget", labels)

# MLP and forest at three fitting seeds on nominal-11.
seeds = [SEED] + M["sensitivity_seeds"]
fig, axes = new_figure(2)
for ax, target in zip(axes, TARGETS):
    for method in M["sensitivity_methods"]:
        y = [rmse("fit_sensitivity", STUDY, method, target, fit_seed=s) for s in seeds]
        ax.plot(seeds, y, "o", label=NAMES[method])
save(fig, axes, "pred-fit-seeds", [ANGLE, VELOCITY], "Fit seed (same dataset)")
print("14 figures written to out/figures/")
