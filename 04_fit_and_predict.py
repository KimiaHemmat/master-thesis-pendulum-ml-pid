"""Step 4: choose the predictor settings, fit the final models and evaluate them.

Each model predicts the state increment [d_theta, d_omega] of one step (small and smooth,
easier to learn than the next state) from [sin(theta), cos(theta), omega, u]; sin and cos
make the input periodic in the angle. Inputs and targets are standardized with the
fitting rows only.
A: choose the settings of every grid on the validation rows of nominal-11 (Sec. 4.6-4.7).
B: fit the 22 final models (Sec. 4.8). C: one-step and replay errors (Sec. 3.6-3.7).
D: time of one prediction call (Sec. 3.8). The fitted models are kept in memory only.

Output: out/fits.csv (Tables 4.4, 5.7 and 5.8), prediction_metrics.csv,
replay_metrics.csv, example_predictions.csv, Tables 3.3, 4.6 and 5.6,
out/text/04_fit_and_predict.csv.
"""
import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"                     # one thread: repeatable sums, fair timings

import copy
import itertools
import json
import pickle
import time

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from pendulum import P, DT, FACTS, NAMES, NOMINAL, SEED, STUDY, LEARNED, BASELINES
from pendulum import wrap, pick, say, write_csv, write_table

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)

M = P["models"]
T = P["timing"]
SPLITS = ["train", "validation", "test"]
N_MODELS = len(LEARNED) + len(BASELINES)


def features(theta, omega, u):
    """Predictor inputs [sin(theta), cos(theta), omega, u] (thesis Eq. 4.4).
    sin and cos make the input periodic: theta and theta + 2 pi are the same pose."""
    return np.stack((np.sin(theta), np.cos(theta), omega, u), axis=-1)


def load(name):
    """Read out/data/<name>.csv as columns, and add the inputs X and the targets Y."""
    table = np.genfromtxt(f"out/data/{name}.csv", delimiter=",", names=True,
                          dtype=None, encoding=None)
    d = {key: table[key] for key in table.dtype.names}
    d["X"] = features(d["theta"], d["omega"], d["u"])
    d_theta, d_omega = d["theta_next"] - d["theta"], d["omega_next"] - d["omega"]
    d["Y"] = np.stack((d_theta, d_omega), axis=-1)
    return d


def fitting_rows(d, scope):
    """Fitting inputs and targets, then validation inputs and targets of a dataset.
    scope: "main" = the 4,000-row subset, "750" = its 750-row subset, "all" = all rows."""
    if scope == "main":
        fit = d["fit_main"] == 1
    elif scope == "750":
        fit = d["fit_750"] == 1
    else:
        fit = d["split"] == "train"
    val = d["split"] == "validation"
    return d["X"][fit], d["Y"][fit], d["X"][val], d["Y"][val]


def make_estimator(method, hp, seed):
    """The scikit-learn regressors. Each predicts both standardized increments."""
    if method == "svr":                        # one RBF-kernel SVR per target
        svr = SVR(kernel="rbf", C=hp["C"], epsilon=hp["epsilon"], gamma=hp["gamma"])
        return MultiOutputRegressor(svr)
    if method == "ridge":                      # polynomial features, then ridge
        return make_pipeline(PolynomialFeatures(degree=hp["degree"], include_bias=False),
                             Ridge(alpha=hp["alpha"], solver="svd"))
    if method == "forest":                     # one forest for both targets
        return RandomForestRegressor(n_estimators=hp["n_estimators"],
                                     max_depth=hp["max_depth"],
                                     min_samples_leaf=hp["min_samples_leaf"],
                                     random_state=seed)
    g = M["gpr"]                               # GPR: fixed amplitude, fitted length scale
    length, bounds = g["length_scale"], tuple(g["length_scale_bounds"])
    if hp["kernel"] == "rbf":
        base = RBF(length_scale=length, length_scale_bounds=bounds)
    else:
        base = Matern(length_scale=length, length_scale_bounds=bounds, nu=g["matern_nu"])
    kernel = ConstantKernel(g["amplitude"], constant_value_bounds="fixed") * base
    return GaussianProcessRegressor(kernel=kernel, alpha=hp["alpha"], random_state=seed,
                                    n_restarts_optimizer=g["optimizer_restarts"])


def train_mlp(hp, seed, zx, zy, zvx, zvy):
    """Adam on minibatches. Early stopping limits overfitting: the weights of the lowest
    validation loss are kept, and training stops when the loss has not fallen by more
    than 1e-6 below its value at the last real improvement for 20 epochs (patience), or
    at the epoch cap."""
    s = M["mlp"]
    torch.manual_seed(seed)                    # the initial weights depend on the seed
    w = hp["hidden_dim"]
    net = torch.nn.Sequential(torch.nn.Linear(4, w), torch.nn.Tanh(),
                              torch.nn.Linear(w, w), torch.nn.Tanh(),
                              torch.nn.Linear(w, 2))
    optimizer = torch.optim.Adam(net.parameters(), lr=hp["learning_rate"],
                                 weight_decay=hp["weight_decay"])
    x = torch.as_tensor(zx, dtype=torch.float32)
    y = torch.as_tensor(zy, dtype=torch.float32)
    vx = torch.as_tensor(zvx, dtype=torch.float32)
    vy = torch.as_tensor(zvy, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y), batch_size=s["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(seed))
    best, best_epoch, best_weights = float("inf"), 0, None
    reference, waited, stop = float("inf"), 0, "cap"
    for epoch in range(1, s["epoch_cap"] + 1):
        for xb, yb in loader:
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(net(xb), yb).backward()
            optimizer.step()
        with torch.no_grad():
            val_loss = torch.nn.functional.mse_loss(net(vx), vy).item()
        if val_loss < best:                    # keep the weights of the lowest loss
            best, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(net.state_dict())
        if reference - val_loss > s["min_improvement"]:
            reference, waited = val_loss, 0
        else:
            waited += 1
        if waited >= s["patience"]:
            stop = "patience"
            break
    net.load_state_dict(best_weights)
    return net, {"selected_epoch": best_epoch, "epochs": epoch, "stop": stop,
                 "val_score": best}


def fit(method, hp, seed, X, Y, VX, VY):
    """Standardize inputs and targets (mean 0, std 1, from the fitting rows only) so that
    all columns have a similar scale, then fit one model."""
    start = time.perf_counter()
    x_scaler, y_scaler = StandardScaler().fit(X), StandardScaler().fit(Y)
    zx, zy = x_scaler.transform(X), y_scaler.transform(Y)
    zvx, zvy = x_scaler.transform(VX), y_scaler.transform(VY)
    scaled = time.perf_counter()
    model = {"method": method, "x_mean": x_scaler.mean_, "x_scale": x_scaler.scale_,
             "y_mean": y_scaler.mean_, "y_scale": y_scaler.scale_}
    if method == "mlp":
        model["net"], info = train_mlp(hp, seed, zx, zy, zvx, zvy)
    else:
        model["est"] = make_estimator(method, hp, seed).fit(zx, zy)
        val_score = np.mean((model["est"].predict(zvx) - zvy) ** 2)
        info = {"selected_epoch": "", "epochs": 0, "stop": "non_iterative",
                "val_score": float(val_score)}
    info["fit_rows"] = len(X)
    info["preprocess_s"] = scaled - start
    info["fit_s"] = time.perf_counter() - scaled
    return model, info


def predict(model, X):
    """Predicted increments [d_theta, d_omega] for raw input rows X. Learned models work
    in standardized units: scale the inputs, predict, scale the outputs back. Rows with a
    non-finite input are not predicted; they return NaN."""
    out = np.full((len(X), 2), np.nan)
    ok = np.isfinite(X).all(axis=1)
    x = X[ok]
    if len(x) == 0:
        return out
    if model["method"] == "persistence":       # the next state equals the present one
        out[ok] = 0.0
    elif model["method"] == "constant_velocity":    # the angle moves on at omega
        out[ok, 0] = DT * x[:, 2]
        out[ok, 1] = 0.0
    else:
        z = (x - model["x_mean"]) / model["x_scale"]
        if model["method"] == "mlp":
            with torch.no_grad():
                z = model["net"](torch.as_tensor(z, dtype=torch.float32)).numpy()
        else:
            z = model["est"].predict(z)
        out[ok] = z * model["y_scale"] + model["y_mean"]
    return out


data = {name: load(name) for name in NOMINAL}
for variant in P["data"]["shifts"]:
    data["shift-" + variant] = load("shift-" + variant)

# ---- A: choose the settings on validation data (Sec. 4.6-4.7, Table 4.6) --------------
chosen, choices = {}, []
for method in LEARNED + ["gpr"]:
    names = list(M["grids"][method])
    candidates = []
    for values in itertools.product(*M["grids"][method].values()):
        candidates.append(dict(zip(names, values)))    # the last setting varies fastest
    scope = "750" if method == "gpr" else "main"       # GPR has its own, smaller search
    start = time.perf_counter()
    scores = []
    for hp in candidates:
        X, Y, VX, VY = fitting_rows(data[STUDY], scope)
        _, info = fit(method, hp, SEED, X, Y, VX, VY)
        scores.append(info["val_score"])
        print(f"  {method} {hp}: validation score {info['val_score']:.6g}")
    if method == "gpr":
        say(f"GPR search seconds (limit {M['gpr']['time_limit_s']} s)",
            f"{time.perf_counter() - start:.2f}")
    best = int(np.argmin(scores))              # the lowest index wins a tie
    chosen[method] = candidates[best]
    choices.append({"method": NAMES[method], "candidate": f"c{best:02d}",
                    "hyperparameters": json.dumps(chosen[method]),
                    "candidates": len(scores),
                    "completed": int(np.isfinite(scores).sum())})
    print(f"{method}: chose c{best:02d} {chosen[method]}")
write_table("model_choices", choices)

# ---- B: the 22 final fits (Sec. 4.8) -----------------------------------------------
plan = []                                      # (dataset, method, fit seed, scope)
for name in NOMINAL:                           # 12 main fits
    for method in LEARNED:
        plan.append((name, method, SEED, "main"))
for method in M["sensitivity_methods"]:        # 4 more fit seeds on nominal-11
    for seed in M["sensitivity_seeds"]:
        plan.append((STUDY, method, seed, "main"))
plan.append((STUDY, M["budget_method"], SEED, "all"))     # the data-budget fit
for method in LEARNED + ["gpr"]:               # the 750-row comparison
    plan.append((STUDY, method, SEED, "750"))
models, fits = {}, []
for name, method, seed, scope in plan:
    X, Y, VX, VY = fitting_rows(data[name], scope)
    model, info = fit(method, chosen[method], seed, X, Y, VX, VY)
    models[(name, method, seed, scope)] = model
    row = {"dataset": name, "method": method, "fit_seed": seed, "scope": scope}
    row.update(info)
    row["mlp_parameters"] = ""
    if method == "mlp":
        row["mlp_parameters"] = sum(p.numel() for p in model["net"].parameters())
    row["model_bytes"] = len(pickle.dumps(model))      # size of the fitted model
    fits.append(row)
    print(f"{name} {method} seed {seed} {scope}: validation {info['val_score']:.6g}")
say("distinct fits", len(fits))
sizes = []                                     # Table 4.3: the layers of the network
for layer in models[(STUDY, "mlp", SEED, "main")]["net"]:
    if isinstance(layer, torch.nn.Linear):
        sizes.append(sum(p.numel() for p in layer.parameters()))
say("MLP parameters", " + ".join(str(n) for n in sizes) + f" = {sum(sizes)}")

# ---- C: one-step and replay errors (Table 3.3) ---------------------------------------
baseline_keys = [("-", b, "-", "-") for b in BASELINES]
for key in baseline_keys:
    models[key] = {"method": key[1]}
shifts = ["shift-" + variant for variant in P["data"]["shifts"]]
cases = []                                     # (family, dataset, model, splits)
for name in NOMINAL:
    for method in LEARNED:
        cases.append(("nominal_one_step", name, (name, method, SEED, "main"), SPLITS))
    for key in baseline_keys:
        cases.append(("nominal_one_step", name, key, SPLITS))
for shift in shifts:
    for name in NOMINAL:
        for method in LEARNED:
            key = (name, method, SEED, "main")
            cases.append(("parameter_shift", shift, key, ["evaluation_only"]))
    for key in baseline_keys:
        cases.append(("parameter_shift", shift, key, ["evaluation_only"]))
for method in M["sensitivity_methods"]:
    for seed in [SEED] + M["sensitivity_seeds"]:
        cases.append(("fit_sensitivity", STUDY, (STUDY, method, seed, "main"), SPLITS))
for scope in ("main", "all"):
    cases.append(("data_budget", STUDY, (STUDY, M["budget_method"], SEED, scope), SPLITS))
for method in LEARNED + ["gpr"]:
    cases.append(("conditional_gpr", STUDY, (STUDY, method, SEED, "750"), SPLITS))
for key in baseline_keys:
    cases.append(("conditional_gpr", STUDY, key, SPLITS))

errors = []                                    # per case, split, rollout type, target
n_cases, n_rows, rows_per_split, failed = {}, {}, {}, 0
for family, name, key, splits in cases:
    d, model = data[name], models[key]
    fit_dataset, method, fit_seed, scope = key
    n_cases[family] = n_cases.get(family, 0) + 1
    for split in splits:
        in_split = d["split"] == split
        increments = predict(model, d["X"][in_split])
        failed += int(np.isnan(increments).any(axis=1).sum())
        # Angle errors are circular (wrapped); velocity errors are plain differences.
        angle = wrap(d["theta"][in_split] + increments[:, 0] - d["theta_next"][in_split])
        velocity = d["omega"][in_split] + increments[:, 1] - d["omega_next"][in_split]
        rollout, kind = d["rollout"][in_split], d["type"][in_split]
        groups = [("all", np.ones(len(angle), dtype=bool))]
        if family == "nominal_one_step" and split == "test":
            groups.append(("random", kind == "random"))
            groups.append(("pid", kind == "pid"))
        for rollout_type, mask in groups:
            for target, e in (("theta_next", angle), ("omega_next", velocity)):
                errors.append({
                    "family": family, "dataset": name, "fit_dataset": fit_dataset,
                    "method": method, "fit_seed": fit_seed, "scope": scope,
                    "split": split, "rollout_type": rollout_type, "target": target,
                    "rmse": float(np.sqrt(np.mean(e[mask] ** 2))),
                    "transitions": int(mask.sum()),
                    "rollouts": len(np.unique(rollout[mask]))})
        n_rows[family] = n_rows.get(family, 0) + len(angle)
        rows_per_split[split] = rows_per_split.get(split, 0) + len(angle)
write_csv("out/prediction_metrics.csv", errors)

# Replay: from anchors 0, 100, ..., 400 of every test rollout the model is fed its own
# predicted state and the recorded torques, for 10, 25 and 50 steps (0.2, 0.5, 1 s).
H = max(P["prediction"]["replay_horizons"])
replay = []
windows = rollouts = 0
for name in NOMINAL:
    d = data[name]
    test_rollouts = np.unique(d["rollout"][d["split"] == "test"])
    rows_of_window = []                        # the dataset rows of each window
    for r in test_rollouts:
        for anchor in P["prediction"]["replay_anchors"]:
            first = np.flatnonzero((d["rollout"] == r) & (d["step"] == anchor))[0]
            rows_of_window.append(first + np.arange(H))
    idx = np.array(rows_of_window)
    windows += len(idx)
    rollouts += len(test_rollouts)
    truth = np.zeros((len(idx), H + 1, 2))     # [window, step, (angle, velocity)]
    truth[:, 0] = np.stack((d["theta"][idx[:, 0]], d["omega"][idx[:, 0]]), axis=-1)
    truth[:, 1:] = np.stack((d["theta_next"][idx], d["omega_next"][idx]), axis=-1)
    for method in LEARNED + BASELINES:
        key = ("-", method, "-", "-")
        if method in LEARNED:
            key = (name, method, SEED, "main")
        pred = np.zeros_like(truth)
        pred[:, 0] = truth[:, 0]               # the state is measured only at the anchor
        for j in range(H):
            x = features(pred[:, j, 0], pred[:, j, 1], d["u"][idx[:, j]])
            pred[:, j + 1] = pred[:, j] + predict(models[key], x)
        for h in P["prediction"]["replay_horizons"]:
            complete = int(np.isfinite(pred[:, :h + 1]).all(axis=(1, 2)).sum())
            residual = pred[:, 1:h + 1] - truth[:, 1:h + 1]
            targets = {"theta_next": wrap(residual[..., 0]),
                       "omega_next": residual[..., 1],
                       "theta_next_raw": residual[..., 0]}      # raw: unwrapped angle
            for target, e in targets.items():
                for scope, part in (("all_steps", e), ("terminal", e[:, -1])):
                    replay.append({"dataset": name, "method": method, "horizon": h,
                                   "scope": scope, "target": target,
                                   "rmse": float(np.sqrt(np.mean(part**2))),
                                   "samples": part.size, "windows": len(idx),
                                   "complete_windows": complete})
write_csv("out/replay_metrics.csv", replay)

# Figure 5.5: the lowest-numbered random-torque test rollout of nominal-11: the true next
# state and the predictions of the six predictors.
d = data[STUDY]
rollout = d["rollout"][(d["split"] == "test") & (d["type"] == "random")].min()
rows = d["rollout"] == rollout
say("Figure 5.5: lowest random-torque test rollout of nominal-11", int(rollout))
columns = {"step": d["step"][rows], "truth_theta_next": d["theta_next"][rows],
           "truth_omega_next": d["omega_next"][rows]}
for method in LEARNED + BASELINES:
    key = (STUDY, method, SEED, "main") if method in LEARNED else ("-", method, "-", "-")
    increments = predict(models[key], d["X"][rows])
    columns[method + "_theta_next"] = d["theta"][rows] + increments[:, 0]
    columns[method + "_omega_next"] = d["omega"][rows] + increments[:, 1]
np.savetxt("out/example_predictions.csv", np.column_stack(list(columns.values())),
           delimiter=",", header=",".join(columns), comments="", fmt="%.17g")

# Table 3.3 and the numbers quoted in the text (Sec. 3.6-3.7, 5.4-5.5).
plan_rows = []
for family in n_cases:
    plan_rows.append({"family": family, "cases": n_cases[family],
                      "one_step_rows": n_rows[family]})
plan_rows.append({"family": "autoregressive_replay", "cases": len(NOMINAL) * N_MODELS,
                  "one_step_rows": 0})
plan_rows.append({"family": "total", "cases": sum(r["cases"] for r in plan_rows),
                  "one_step_rows": sum(r["one_step_rows"] for r in plan_rows)})
write_table("prediction_plan", plan_rows)
say("one-step rows per split", ", ".join(f"{k} {v}" for k, v in rows_per_split.items()))
say("failed one-step predictions", failed)
all_steps = pick(replay, target="theta_next", scope="all_steps")
say("replay paths / horizon windows scored / complete",
    f"{N_MODELS * windows} / {sum(r['windows'] for r in all_steps)} / "
    f"{sum(r['complete_windows'] for r in all_steps)}")
for h in P["prediction"]["replay_horizons"]:
    say(f"replay horizon {h} steps, per method: datasets / rollouts / windows / "
        "all-step samples / terminal samples",
        f"{len(NOMINAL)} / {rollouts} / {windows} / {windows * h} / {windows}")

# ---- D: time of one prediction call, median of 5 calls after 2 warm-ups (Sec. 3.8) ----
def call_time(model, X, n_rows):
    """Median seconds of one predict call on n_rows rows (rows repeat if X is shorter)."""
    batch = X[np.arange(n_rows) % len(X)]
    for _ in range(T["warmups"]):
        predict(model, batch)
    times = []
    for _ in range(T["timed_batches"]):
        start = time.perf_counter()
        predict(model, batch)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


for f in fits:
    d = data[f["dataset"]]
    X = d["X"][d["split"] == "validation"]
    for n_rows in T["batch_sizes"]:
        model = models[(f["dataset"], f["method"], f["fit_seed"], f["scope"])]
        f[f"batch_{n_rows}_s"] = call_time(model, X, n_rows)
write_csv("out/fits.csv", fits)
X = data[STUDY]["X"][data[STUDY]["split"] == "validation"]
baseline_cost = []                             # Table 5.6
for key in baseline_keys:
    for n_rows in T["batch_sizes"]:
        baseline_cost.append({"predictor": NAMES[key[1]], "batch_rows": n_rows,
                              "median_batch_s": call_time(models[key], X, n_rows)})
write_table("baseline_cost", baseline_cost)
write_csv("out/text/04_fit_and_predict.csv", FACTS)
