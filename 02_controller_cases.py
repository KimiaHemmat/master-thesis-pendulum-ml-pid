"""Step 2: simulate every controller design on every test case (Sec. 3.3-3.4, 5.2).

Designs: the manual PID and the five PIDs tuned in step 1.
Cases (cases.json): 3 training starts, 2 diagnostic starts, 4 illustrative cases and a
grid of 18 starts x 7 variants (mass, damping, disturbance pulses): 135 cases.

Output: out/control_runs.csv, out/control_summary.csv (grid variants per design),
out/trajectories/ (Figure 5.1), Tables 5.1, 5.2 and 5.6, out/text/02_*.csv.
"""
import math
import os
import time

import numpy as np

from pendulum import P, CASES, FACTS, simulate, control_metrics, pid
from pendulum import one, pick, percent, say, read_csv, write_csv, write_table

UMAX = P["plant"]["torque_limit"]
PRIMARY = P["bo"]["primary_seed"]
GAINS = ["kp", "ki", "kd", "integral_limit"]
SHOWN = [("manual", "-", "Manual PID"), ("bo", PRIMARY, f"BO-PID ({PRIMARY})")]


def new_case(case_id, group, variant, offset, omega, pulse, change):
    return {"id": case_id, "group": group, "variant": variant, "offset": offset,
            "omega": omega, "pulse": pulse, "change": change}


def case_list():
    """The 135 cases in the thesis order. A start is pi + offset [rad], omega [rad/s]."""
    cases = []
    for c in CASES["training"]:
        cases.append(new_case("train--" + c["id"], "train", c["id"], c["offset_rad"],
                              c["omega_rad_s"], CASES["training_pulse"], {}))
    for c in CASES["diagnostics"]:
        cases.append(new_case("diagnostic--" + c["id"], "diagnostic", c["id"],
                              c["offset_rad"], c["omega_rad_s"],
                              CASES["diagnostic_pulse"], {}))
    for c in CASES["illustrative"]:
        cases.append(new_case("illustrative--" + c["id"], "illustrative", c["id"],
                              c["offset_rad"], c["omega_rad_s"], c["pulse"], c["change"]))
    for a, offset in enumerate(CASES["grid_offsets_rad"]):
        for w, omega in enumerate(CASES["grid_omegas_rad_s"]):
            for v in CASES["grid_variants"]:
                case_id = f"grid--a{a:02d}--w{w:02d}--{v['id']}"
                cases.append(new_case(case_id, "grid", v["id"], offset, omega,
                                      v["pulse"], v["change"]))
    return cases


designs = [("manual", "-", P["manual_gains"])]     # then the gains selected in step 1
for row in read_csv("out/tables/bo_selection.csv"):
    designs.append(("bo", row["seed"], {name: row[name] for name in GAINS}))

# Cases of Table 5.1 and Figure 5.1: two illustrative cases and the first
# negative-pulse grid case (the one with the lowest case id).
cases = case_list()
NOMINAL_CASE = "illustrative--nominal_near_upright"
PULSE_CASE = "illustrative--disturbance_pulse"
for case in cases:
    if case["group"] == "grid" and case["pulse"] == "negative":
        NEGATIVE_CASE = case["id"]
        break
plotted = {NOMINAL_CASE: "nominal", PULSE_CASE: "positive_pulse",
           NEGATIVE_CASE: "negative_pulse"}

os.makedirs("out/trajectories", exist_ok=True)
runs = []
for design, bo_seed, gains in designs:
    for case in cases:
        plant = dict(P["plant"])
        plant.update(case["change"])           # one plant parameter changed at a time
        sim = simulate(gains, np.pi + case["offset"], case["omega"], plant,
                       P["controller_duration"], case["pulse"])
        row = {"design": design, "bo_seed": bo_seed, "case": case["id"],
               "group": case["group"], "variant": case["variant"],
               "pulse": case["pulse"] or "none"}
        row.update(control_metrics(sim, UMAX, case["pulse"]))
        runs.append(row)
        if case["id"] in plotted and (design == "manual" or bo_seed == PRIMARY):
            names = ["t", "theta", "omega", "u", "d", "e"]
            columns = np.column_stack([sim[key] for key in names])
            np.savetxt(f"out/trajectories/{plotted[case['id']]}_{design}.csv", columns,
                       delimiter=",", header=",".join(names), comments="", fmt="%.17g")
write_csv("out/control_runs.csv", runs)

# Summary of each grid variant (18 starts) per design: success counts and mean R, Eu, Ts.
# The means use the finite values; the settling time exists only for successful runs.
summary = []
for design, bo_seed, _ in designs:
    for v in CASES["grid_variants"]:
        part = pick(runs, design=design, bo_seed=bo_seed, group="grid", variant=v["id"])
        row = {"design": design, "bo_seed": bo_seed, "variant": v["id"],
               "cases": len(part), "successes": sum(r["success"] for r in part),
               "numerical_failures": sum(r["numerical_failed"] for r in part)}
        for key in ("rmse", "effort", "settling"):
            values = [r[key] for r in part if math.isfinite(r[key])]
            row[key + "_mean"] = np.mean(values) if values else math.nan
        summary.append(row)
write_csv("out/control_summary.csv", summary)

# Table 5.1: manual PID and the primary BO design on three cases. Table 5.2: grid.
for table, case_id in (("nominal", NOMINAL_CASE), ("pulse", PULSE_CASE),
                       ("failure", NEGATIVE_CASE)):
    rows = []
    for design, bo_seed, label in SHOWN:
        r = one(runs, design=design, bo_seed=bo_seed, case=case_id)
        rows.append({"design": label, "R": r["rmse"], "IAE": r["iae"], "E_u": r["effort"],
                     "T_s": r["settling"], "T_r": r["recovery"]})
    write_table(table, rows)
rows = []
for design, bo_seed, label in SHOWN:
    for v in CASES["grid_variants"]:
        s = one(summary, design=design, bo_seed=bo_seed, variant=v["id"])
        rows.append({"variant": v["id"].replace("_", " "), "design": label,
                     "success": f"{s['successes']}/{s['cases']}",
                     "R_mean": s["rmse_mean"], "E_u_mean": s["effort_mean"],
                     "T_s_mean_successful": s["settling_mean"]})
write_table("grid", rows)

# ---- Numbers quoted in the text (Sec. 3.3-3.4, 5.2) ---------------------------------
manual = {}
for row in pick(runs, design="manual"):
    manual[row["case"]] = row
bo_runs = pick(runs, design="bo")
evaluation = [r for r in runs if r["group"] in ("illustrative", "grid")]
say("controller rollouts / BO-minus-manual pairs", f"{len(runs)} / {len(bo_runs)}")
say("evaluation rollouts / evaluation pairs (illustrative and grid cases)",
    f"{len(evaluation)} / {len(evaluation) - len(pick(evaluation, design='manual'))}")
successful = sum(r["success"] for r in runs)
numerical = sum(r["numerical_failed"] for r in runs)
say("successful / finite unsuccessful / numerical failures",
    f"{successful} / {len(runs) - successful - numerical} / {numerical}")
for design, bo_seed, _ in designs:
    mine = pick(runs, design=design, bo_seed=bo_seed)
    grid = pick(mine, group="grid")
    name = "manual" if design == "manual" else f"BO seed {bo_seed}"
    say(f"{name}: successes (all cases / grid cases)",
        f"{sum(r['success'] for r in mine)}/{len(mine)} / "
        f"{sum(r['success'] for r in grid)}/{len(grid)}")
for v in CASES["grid_variants"]:
    counts = sorted({s["successes"] for s in pick(summary, variant=v["id"])})
    say(f"grid successes per 18 starts, {v['id']} (distinct values over the 6 designs)",
        counts)

tol = P["metrics"]["tie_tolerance"]
for seed in P["bo"]["seeds"]:
    better = ties = 0       # pairs: higher RMSE and lower effort / unsuccessful, tied
    for row in pick(bo_runs, bo_seed=seed, group="grid"):
        ref = manual[row["case"]]
        rmse_tie = math.isclose(row["rmse"], ref["rmse"], rel_tol=tol, abs_tol=tol)
        effort_tie = math.isclose(row["effort"], ref["effort"], rel_tol=tol, abs_tol=tol)
        if row["success"] and ref["success"]:
            if row["rmse"] > ref["rmse"] and row["effort"] < ref["effort"]:
                better += 1
        elif not row["success"] and not ref["success"] and rmse_tie and effort_tie:
            ties += 1
    say(f"seed {seed}: successful grid pairs with higher RMSE and lower effort / "
        "unsuccessful tied pairs", f"{better} / {ties}")
trade_offs = 0
illustrative = pick(bo_runs, bo_seed=PRIMARY, group="illustrative")
for row in illustrative:
    ref = manual[row["case"]]
    if row["effort"] < ref["effort"] and row["saturation"] < ref["saturation"]:
        if row["rmse"] > ref["rmse"] and row["settling"] > ref["settling"]:
            trade_offs += 1
say("illustrative cases (primary BO) with lower effort and saturation, higher RMSE, "
    "longer settling", f"{trade_offs} of {len(illustrative)}")
for table, case_id in (("nominal", NOMINAL_CASE), ("pulse", PULSE_CASE),
                       ("failure", NEGATIVE_CASE)):     # why T_s or T_r is NA
    a, b = manual[case_id], one(bo_runs, bo_seed=PRIMARY, case=case_id)
    say(f"{case_id}: pulse / successes (manual, BO) / saturation (manual, BO)",
        f"{a['pulse']} / {a['success']}, {b['success']} / "
        f"{a['saturation']}, {b['saturation']}")
a, b = manual[NOMINAL_CASE], one(bo_runs, bo_seed=PRIMARY, case=NOMINAL_CASE)
for name, key in (("NominalError", "rmse"), ("NominalEffort", "effort"),
                  ("NominalIAE", "iae"), ("NominalSettling", "settling")):
    percent(name, a[key], b[key])

# ---- Table 5.6: time of one PID call (median, min, max of 5 timed batches) -----------
T = P["timing"]
states = []                                    # 1,024 fixed states near the upright pose
for i in range(T["pid_calls"]):
    offset = (i % 61 - 30) / 50                # -0.6 ... 0.6 rad
    omega = ((i * 17) % 81 - 40) / 100         # -0.4 ... 0.4 rad/s
    states.append((np.pi + offset, omega))
timing = []
for design, bo_seed, gains in designs:
    per_call = []
    for batch in range(T["warmups"] + T["timed_batches"]):
        integral = 0.0
        start = time.perf_counter()
        for theta, omega in states:
            _, integral = pid(gains, integral, theta, omega, UMAX)
        if batch >= T["warmups"]:              # the first batches are warm-up
            per_call.append((time.perf_counter() - start) / len(states))
    timing.append({"design": design, "bo_seed": bo_seed, "median_s_per_call":
                   np.median(per_call), "min_s_per_call": min(per_call),
                   "max_s_per_call": max(per_call)})
write_table("controller_cost", timing)
write_csv("out/text/02_controller_cases.csv", FACTS)
