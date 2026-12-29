"""Step 3: generate the transition datasets for the predictors (thesis Sec. 3.5-3.6).

Three nominal datasets (seeds 11, 23, 37; 40 rollouts of 10 s = 500 steps) and four
evaluation-only datasets with one changed plant parameter (seed 53; 20 rollouts).
Even rollouts apply a random torque, odd rollouts the manual PID. Whole rollouts go to
train, validation or test. Each nominal dataset marks 4,000 training rows as the fitting
set (fit_main); nominal-11 marks 750 of them for the GPR comparison (fit_750).

Output: out/data/ (datasets, summary.csv, windings.csv, fit_quotas.csv), out/text/03_*.
"""
import math

import numpy as np

from pendulum import P, FACTS, NOMINAL, STUDY, steps, rk4_step, pid, say, write_csv

D = P["data"]


def split_of(rollout):
    """Whole-rollout split from q = floor(r / 2) mod 10: q in 0-6 train, 7 validation,
    8-9 test (thesis Sec. 3.5)."""
    q = (rollout // 2) % 10
    if q in D["train_index"]:
        return "train"
    if q in D["validation_index"]:
        return "validation"
    return "test"


def generate(seed, n_rollouts, plant, evaluation_only):
    """Rollouts from a seeded random generator: the initial angle and velocity, then one
    random torque per step (random-torque rollouts only). Angles are stored unwrapped."""
    rng = np.random.default_rng(seed)
    theta_range = [m * math.pi for m in D["initial_theta_pi_multiples"]]
    rows = []
    for r in range(n_rollouts):
        kind = "random" if r % 2 == 0 else "pid"
        split = "evaluation_only" if evaluation_only else split_of(r)
        theta = rng.uniform(*theta_range)
        omega = rng.uniform(*D["initial_omega"])
        integral = 0.0
        for k in range(steps(P["dataset_duration"])):
            if kind == "random":
                u = float(rng.uniform(*D["random_torque"]))
            else:
                u, integral = pid(P["manual_gains"], integral, theta, omega,
                                  plant["torque_limit"])
            theta_next, omega_next = rk4_step(theta, omega, u, 0.0, plant)
            rows.append({"rollout": r, "type": kind, "step": k, "split": split,
                         "theta": float(theta), "omega": float(omega), "u": u,
                         "theta_next": float(theta_next), "omega_next": float(omega_next),
                         "fit_main": 0, "fit_750": 0})
            theta, omega = theta_next, omega_next
    return rows


def pick_rows(rows, n_rows, seed, name):
    """Choose n_rows of `rows`: half from the random-torque rollouts, half from the PID
    rollouts, and the same number from each rollout of a type (the first rollouts get one
    extra row when the division leaves a remainder). Rows are drawn without replacement,
    first from the random-torque rollouts, then from the PID rollouts, each in ascending
    rollout order. Returns the chosen rows and the quota of every rollout (`name` is the
    dataset, for the quota table)."""
    rng = np.random.default_rng(seed)
    chosen, quotas = [], []
    for kind in ("random", "pid"):
        rollouts = sorted({row["rollout"] for row in rows if row["type"] == kind})
        base, extra = divmod(n_rows // 2, len(rollouts))
        for i, r in enumerate(rollouts):
            members = [row for row in rows if row["rollout"] == r]
            quota = base + 1 if i < extra else base
            for p in rng.choice(len(members), size=quota, replace=False):
                chosen.append(members[p])
            quotas.append({"dataset": name, "subset_rows": n_rows, "rollout": r,
                           "type": kind, "rows": quota})
    return chosen, quotas


summary, windings, quotas = [], [], []
datasets = {}
for name, seed in zip(NOMINAL, D["nominal_seeds"]):
    rows = generate(seed, D["rollouts"], P["plant"], False)
    train = [row for row in rows if row["split"] == "train"]
    chosen, new_quotas = pick_rows(train, D["main_fit_rows"], D["subset_seed"], name)
    for row in chosen:                         # the row dicts are shared with `rows`
        row["fit_main"] = 1
    quotas += new_quotas
    if name == STUDY:                          # 750 rows nested in the 4,000
        main = [row for row in train if row["fit_main"] == 1]
        chosen, new_quotas = pick_rows(main, D["conditional_rows"],
                                       D["subset_seed"], name)
        for row in chosen:
            row["fit_750"] = 1
        quotas += new_quotas
    datasets[name] = rows
for variant, change in D["shifts"].items():
    plant = dict(P["plant"])
    plant.update(change)
    datasets["shift-" + variant] = generate(D["shift_seed"], D["shift_rollouts"],
                                            plant, True)

for name, rows in datasets.items():
    write_csv(f"out/data/{name}.csv", rows)
    for split in sorted({row["split"] for row in rows}):
        for kind in ("random", "pid"):
            part = [row for row in rows if row["split"] == split and row["type"] == kind]
            summary.append({"dataset": name, "split": split, "type": kind,
                            "rollouts": len({row["rollout"] for row in part}),
                            "transitions": len(part)})
            if name == STUDY:
                # Windings: full turns of the unwrapped angle, floor((theta + pi) / 2 pi).
                last = steps(P["dataset_duration"]) - 1
                angles = [row["theta"] for row in part]
                angles += [row["theta_next"] for row in part if row["step"] == last]
                turns = np.floor((np.array(angles) + np.pi) / (2 * np.pi))
                windings.append({"dataset": name, "split": split, "type": kind,
                                 "winding_min": int(turns.min()),
                                 "winding_max": int(turns.max())})
write_csv("out/data/summary.csv", summary)
write_csv("out/data/windings.csv", windings)
write_csv("out/data/fit_quotas.csv", quotas)

# Numbers quoted in the text (Sec. 3.5-3.6).
total = sum(len(rows) for rows in datasets.values())
say("datasets / generated transitions", f"{len(datasets)} / {total}")
say("transitions per dataset", [len(rows) for rows in datasets.values()])
shifts = [name for name in datasets if name.startswith("shift-")]
first = datasets[shifts[0]]
for name in shifts[1:]:
    other = datasets[name]
    start = random = pid_torque = 0
    for a, b in zip(other, first):
        if a["step"] == 0 and (a["theta"] != b["theta"] or a["omega"] != b["omega"]):
            start += 1
        if a["type"] == "random" and a["u"] != b["u"]:
            random += 1
        if a["type"] == "pid" and a["u"] != b["u"]:
            pid_torque += 1
    say(f"{name} against {shifts[0]}: rollouts with another initial state / "
        "random-torque steps that differ / PID-torque steps that differ",
        f"{start} / {random} / {pid_torque}")
write_csv("out/text/03_make_data.csv", FACTS)
