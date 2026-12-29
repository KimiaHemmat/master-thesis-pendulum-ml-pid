"""Step 5: the prediction-error tables (5.4-5.5) and the comparisons quoted in the text.

Reads the errors written by step 4. All errors are RMSE on the test rollouts; the shifted
datasets have only evaluation rollouts. Angle errors are circular, velocity errors plain.
A comparison is printed as an ordering "A < B < C", from the lowest to the highest error.

Output: Tables 5.4-5.5 in out/tables/ and out/text/05_prediction_tables.csv.
"""
import numpy as np

from pendulum import P, FACTS, NAMES, NOMINAL, SEED, STUDY, LEARNED, METHODS, TARGETS
from pendulum import one, pick, order, percent
from pendulum import read_csv, say, write_csv, write_table

M = P["models"]
HORIZON = max(P["prediction"]["replay_horizons"])      # the longest replay (1 s)

errors = read_csv("out/prediction_metrics.csv")
replay = read_csv("out/replay_metrics.csv")
fits = read_csv("out/fits.csv")


def rmse(family, dataset, method, target, split="test", rollout_type="all", **fit):
    """RMSE of one case. Extra arguments (fit_dataset, fit_seed, scope) pick the fit."""
    row = one(errors, family=family, dataset=dataset, method=method, target=target,
              split=split, rollout_type=rollout_type, **fit)
    return row["rmse"]


# ---- Table 5.4: test RMSE per method; mean and sample SD over the nominal datasets ----
mean = {}                                      # (method, target, rollout type) -> mean
table = []
for rollout_type in ("all", "random", "pid"):
    for target in TARGETS:
        for method in METHODS:
            values = []
            for name in NOMINAL:
                values.append(rmse("nominal_one_step", name, method, target,
                                   rollout_type=rollout_type))
            mean[(method, target, rollout_type)] = np.mean(values)
            if rollout_type == "all":
                table.append({"method": NAMES[method], "target": target,
                              "mean_rmse": np.mean(values),
                              "sample_sd": np.std(values, ddof=1)})
write_table("prediction", table)

for rollout_type in ("all", "random", "pid"):
    for target in TARGETS:
        scores = {}
        for method in METHODS:
            scores[NAMES[method]] = mean[(method, target, rollout_type)]
        say(f"test RMSE order, {target}, {rollout_type} rollouts", order(scores))
larger = 0
for method in METHODS:
    for target in TARGETS:
        if mean[(method, target, "random")] > mean[(method, target, "pid")]:
            larger += 1
say("method/target pairs with larger random-torque than PID error",
    f"{larger} of {len(METHODS) * len(TARGETS)}")
for rollout_type in ("all", "random", "pid"):
    part = pick(errors, family="nominal_one_step", method="svr", target="theta_next",
                split="test", rollout_type=rollout_type)
    say(f"nominal test transitions / rollouts per method, {rollout_type} rollouts",
        f"{sum(r['transitions'] for r in part)} / {sum(r['rollouts'] for r in part)}")
for family in ("data_budget", "fit_sensitivity", "conditional_gpr"):
    part = pick(errors, family=family, split="test", rollout_type="all",
                target="theta_next")
    sizes = sorted({f"{r['transitions']} / {r['rollouts']}" for r in part})
    say(f"{family}: test transitions / rollouts of every case", " and ".join(sizes))

angle_mean = {m: mean[(m, "theta_next", "all")] for m in METHODS}
velocity_mean = {m: mean[(m, "omega_next", "all")] for m in METHODS}
percent("SVRBaselineAngle", angle_mean["constant_velocity"], angle_mean["svr"])
percent("MLPBaselineAngle", angle_mean["constant_velocity"], angle_mean["mlp"])
percent("ForestBaselineAngle", angle_mean["constant_velocity"], angle_mean["forest"])
percent("MLPSVRAngle", angle_mean["svr"], angle_mean["mlp"])
percent("MLPSVRVelocity", velocity_mean["svr"], velocity_mean["mlp"])

# ---- Replay at 1 s: mean over the three datasets (Figure 5.6) -------------------------
at_1s = {}
for method in METHODS:
    for scope in ("all_steps", "terminal"):
        for target in TARGETS:
            part = pick(replay, method=method, scope=scope, target=target,
                        horizon=HORIZON)
            at_1s[(method, scope, target)] = np.mean([r["rmse"] for r in part])
for method in ("svr", "mlp"):
    all_steps = at_1s[(method, "all_steps", "theta_next")]
    terminal = at_1s[(method, "terminal", "theta_next")]
    say(f"{NAMES[method]} replay angle RMSE at 1 s, all-step / terminal",
        f"{all_steps:.6g} / {terminal:.6g}")
    say(f"{NAMES[method]} angle RMSE order: one-step, replay all-step, replay terminal",
        order({"one-step": mean[(method, "theta_next", "all")], "all-step": all_steps,
               "terminal": terminal}))
for scope in ("all_steps", "terminal"):
    for target in TARGETS:
        scores = {}
        for method in METHODS:
            scores[NAMES[method]] = at_1s[(method, scope, target)]
        say(f"replay RMSE order at 1 s, {scope}, {target}", order(scores))

# ---- Figure 5.7: SVR against MLP on the shifted datasets ------------------------------
svr_angle_lower = 0
mlp_velocity_lower = []
for variant in P["data"]["shifts"]:
    for name in NOMINAL:
        score = {}
        for method in ("svr", "mlp"):
            for target in TARGETS:
                score[(method, target)] = rmse("parameter_shift", "shift-" + variant,
                                               method, target, split="evaluation_only",
                                               fit_dataset=name)
        if score[("svr", "theta_next")] < score[("mlp", "theta_next")]:
            svr_angle_lower += 1
        if score[("mlp", "omega_next")] < score[("svr", "omega_next")]:
            mlp_velocity_lower.append(f"{variant}/{name}")
say("shift/fit-dataset combinations with SVR angle below MLP",
    f"{svr_angle_lower} of {len(P['data']['shifts']) * len(NOMINAL)}")
say("shift/fit-dataset combinations with MLP velocity below SVR", mlp_velocity_lower)

# ---- Table 5.5 and Figure 5.8: MLP with 4,000 and with 14,000 fitting rows ------------
budget = []
for scope in ("main", "all"):
    angle = rmse("data_budget", STUDY, "mlp", "theta_next", scope=scope)
    velocity = rmse("data_budget", STUDY, "mlp", "omega_next", scope=scope)
    fit = one(fits, dataset=STUDY, method="mlp", fit_seed=SEED, scope=scope)
    budget.append({"fit_rows": fit["fit_rows"], "angle_rmse": angle,
                   "velocity_rmse": velocity})
write_table("budget", budget)
percent("BudgetAngle", budget[0]["angle_rmse"], budget[1]["angle_rmse"])
percent("BudgetVelocity", budget[0]["velocity_rmse"], budget[1]["velocity_rmse"])
for target, key in (("theta_next", "angle_rmse"), ("omega_next", "velocity_rmse")):
    svr = rmse("nominal_one_step", STUDY, "svr", target)
    say(f"14,000-row MLP against the dataset-11 SVR, {target}",
        order({"MLP 14,000 rows": budget[1][key], "SVR": svr}))

# ---- Table 5.5 and Figure 5.8: three fitting seeds on one dataset ---------------------
table = []
seeds = [SEED] + M["sensitivity_seeds"]
for method in M["sensitivity_methods"]:
    for seed in seeds:
        angle = rmse("fit_sensitivity", STUDY, method, "theta_next", fit_seed=seed)
        velocity = rmse("fit_sensitivity", STUDY, method, "omega_next", fit_seed=seed)
        table.append({"method": NAMES[method], "fit_seed": seed, "angle_rmse": angle,
                      "velocity_rmse": velocity})
write_table("fit_seeds", table)
for target, key in (("theta_next", "angle_rmse"), ("omega_next", "velocity_rmse")):
    scores = {}
    for row in pick(table, method=NAMES["mlp"]):
        scores[f"fit seed {row['fit_seed']}"] = row[key]
    say(f"MLP fit seeds ordered by {target} RMSE", order(scores))

# ---- Table 5.5: the 750-row comparison with GPR ---------------------------------------
table = []
for method in LEARNED + ["gpr", "persistence", "constant_velocity"]:
    table.append({"method": NAMES[method],
                  "angle_rmse": rmse("conditional_gpr", STUDY, method, "theta_next"),
                  "velocity_rmse": rmse("conditional_gpr", STUDY, method, "omega_next")})
write_table("gpr", table)
for key in ("angle_rmse", "velocity_rmse"):
    scores = {}
    for row in table:
        scores[row["method"]] = row[key]
    say(f"750-row comparison, {key} order", order(scores))

# ---- Computation time (measurements of this computer) --------------------------------
single = {}
fit_seconds = {}
for method in LEARNED:
    fit = one(fits, dataset=STUDY, method=method, fit_seed=SEED, scope="main")
    single[NAMES[method]] = fit["batch_1_s"]
    fit_seconds[NAMES[method]] = fit["fit_s"]
say("single-row call time order, nominal-11 main fits", order(single))
say("fit time order, nominal-11 main fits", order(fit_seconds))
write_csv("out/text/05_prediction_tables.csv", FACTS)
