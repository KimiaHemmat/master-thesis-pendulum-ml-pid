"""Step 1: tune the PID gains with Bayesian optimization (Optuna TPE).

Each of the five optimizer seeds makes 40 trials. Trial 0 is the manual design
(queued first, counted inside the 40). The value J of a trial is the mean cost of the
three training cases (thesis Eq. 4.2). The selected design of a seed is its trial with
the lowest J.

Output: out/bo_trials.csv (every trial), out/tables/bo_selection.csv (Tables 4.2 and 5.3)
and out/text/01_tune_pid.csv (numbers quoted in the text).
"""
import numpy as np
import optuna

from pendulum import P, CASES, FACTS, simulate, control_metrics
from pendulum import percent, say, write_csv, write_table

BO = P["bo"]
GAINS = ["kp", "ki", "kd", "integral_limit"]   # the order in which gains are proposed


def case_cost(gains, case):
    """Cost of one training case (thesis Eq. 4.2): R + 0.02 Eu + 0.05 Ts if it settles,
    R + 0.02 Eu + 100 if it does not, and 1e6 for a numerical failure."""
    sim = simulate(gains, np.pi + case["offset_rad"], case["omega_rad_s"], P["plant"],
                   P["controller_duration"], CASES["training_pulse"])
    m = control_metrics(sim, P["plant"]["torque_limit"])
    if m["numerical_failed"]:
        return BO["failure_cost"]
    cost = m["rmse"] + BO["effort_weight"] * m["effort"]
    if m["success"]:
        return cost + BO["settling_weight"] * m["settling"]
    return cost + BO["unsettled_penalty"]


def objective(trial):
    """Optuna calls this once per trial: propose gains, return J."""
    gains = {}
    for name in GAINS:
        gains[name] = trial.suggest_float(name, *BO["bounds"][name])
    costs = [case_cost(gains, case) for case in CASES["training"]]
    trial.set_user_attr("costs", costs)
    return sum(costs) / len(costs)


optuna.logging.set_verbosity(optuna.logging.WARNING)
trial_rows, selection = [], []
for seed in BO["seeds"]:
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=BO["startup_trials"])
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(P["manual_gains"])     # trial 0 is the manual design
    study.optimize(objective, n_trials=BO["trials"])
    best = study.best_trial                    # the trial with the lowest J
    for trial in study.trials:
        row = {"seed": seed, "trial": trial.number}
        for name in GAINS:
            row[name] = trial.params[name]
        for case, cost in zip(CASES["training"], trial.user_attrs["costs"]):
            row["cost_" + case["id"]] = cost
        row["J"] = trial.value
        row["duration_s"] = trial.duration.total_seconds()
        trial_rows.append(row)
    row = {"seed": seed, "trial": best.number}
    for name in GAINS:
        row[name] = best.params[name]
    row["manual_J"] = study.trials[0].value
    row["selected_J"] = best.value
    row["trial_elapsed_s"] = sum(t.duration.total_seconds() for t in study.trials)
    selection.append(row)
    print(f"seed {seed}: best trial {best.number}, J = {best.value:.6f} "
          f"(manual J = {study.trials[0].value:.6f})")

write_csv("out/bo_trials.csv", trial_rows)
write_table("bo_selection", selection)

# Numbers quoted in the text (Sec. 4.2 and 5.3).
finite_costs = 0
for row in trial_rows:
    for key, value in row.items():
        if key.startswith("cost_") and np.isfinite(value):
            finite_costs += 1
say("BO trials / finite training-case costs", f"{len(trial_rows)} / {finite_costs}")
improved = 0
gain_sets = []
for row in selection:
    if row["selected_J"] < row["manual_J"]:
        improved += 1
    if row["seed"] == BO["primary_seed"]:
        primary = row
    gains = tuple(row[name] for name in GAINS)
    if gains not in gain_sets:
        gain_sets.append(gains)
lower = [row["seed"] for row in selection if row["selected_J"] < primary["selected_J"]]
say("studies whose selected J is below the manual J", f"{improved} of {len(selection)}")
say("seeds with a lower selected J than the primary seed", lower)
say("distinct selected gain sets", len(gain_sets))
percent("TrainingObjective", primary["manual_J"], primary["selected_J"])
write_csv("out/text/01_tune_pid.csv", FACTS)
