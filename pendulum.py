"""Shared code: settings, the pendulum, RK4, the PID law, control metrics, helpers.

Angle convention: theta = 0 hangs down, theta = pi is upright (the reference).
The simulated angle is never wrapped; only the error theta - pi is wrapped.
"""
import csv
import json
import math
import os
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

with open("params.json") as f:
    P = json.load(f)
with open("cases.json") as f:
    CASES = json.load(f)

DT = P["dt"]                                   # sample time [s]
NOMINAL = [f"nominal-{seed}" for seed in P["data"]["nominal_seeds"]]
NAMES = {"svr": "SVR", "mlp": "MLP", "ridge": "Poly. ridge", "forest": "Forest",
         "gpr": "GPR", "persistence": "Persistence",
         "constant_velocity": "Const. velocity"}
SEED = P["models"]["fit_seed"]                 # fit seed of the main fits
STUDY = P["models"]["study_dataset"]           # dataset of the single-dataset studies
LEARNED = ["svr", "mlp", "ridge", "forest"]
BASELINES = ["persistence", "constant_velocity"]
METHODS = LEARNED + BASELINES
TARGETS = ["theta_next", "omega_next"]         # next angle, next velocity
FACTS = []                                     # numbers quoted in the thesis text


# ---- The pendulum and its PID controller -------------------------------------------
def steps(seconds):
    """Number of sample intervals in a time span."""
    return round(seconds / DT)


def wrap(angle):
    """Wrap an angle (or an array of angles) to [-pi, pi): the shortest way round."""
    wrapped = np.arctan2(np.sin(angle), np.cos(angle))
    return np.where(wrapped == np.pi, -np.pi, wrapped)


def derivatives(theta, omega, u, d, plant):
    """Pendulum equation: omega_dot = (u + d - b*omega - m*g*l*sin(theta)) / (m*l^2)."""
    m, l, b, g = plant["mass"], plant["length"], plant["damping"], plant["gravity"]
    return omega, (u + d - b * omega - m * g * l * np.sin(theta)) / (m * l**2)


def rk4_step(theta, omega, u, d, plant):
    """One Runge-Kutta 4 step of length DT: four slopes, weighted 1-2-2-1.
    The torque u and the disturbance d are held constant over the step."""
    k1t, k1o = derivatives(theta, omega, u, d, plant)
    k2t, k2o = derivatives(theta + 0.5 * DT * k1t, omega + 0.5 * DT * k1o, u, d, plant)
    k3t, k3o = derivatives(theta + 0.5 * DT * k2t, omega + 0.5 * DT * k2o, u, d, plant)
    k4t, k4o = derivatives(theta + DT * k3t, omega + DT * k3o, u, d, plant)
    new_theta = theta + (DT / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t)
    new_omega = omega + (DT / 6.0) * (k1o + 2.0 * k2o + 2.0 * k3o + k4o)
    return new_theta, new_omega


def pid(gains, integral, theta, omega, umax):
    """Discrete PID law (thesis Eq. 4.1) on the error e = theta - pi.
    The derivative term is the measured omega. Anti-windup: the integral is clamped to
    +-integral_limit. The torque is clipped to the actuator limit. Returns the torque
    and the updated integral."""
    e = float(wrap(theta - np.pi))
    limit = gains["integral_limit"]
    integral = float(np.clip(integral + e * DT, -limit, limit))
    v = -(gains["kp"] * e + gains["ki"] * integral + gains["kd"] * omega)
    return float(np.clip(v, -umax, umax)), integral


def pulse_steps(pulse):
    """Half-open pulse [start, end) as sample indices: (first, end, amplitude)."""
    if pulse is None:
        return 0, 0, 0.0
    p = P["pulses"][pulse]
    return steps(p["start"]), steps(p["end"]), p["amplitude"]


def simulate(gains, theta0, omega0, plant, duration, pulse=None):
    """Closed-loop simulation with the PID: time, states, torques, disturbance, error."""
    n = steps(duration)                        # number of applied intervals
    theta, omega = np.zeros(n + 1), np.zeros(n + 1)
    u, d = np.zeros(n + 1), np.zeros(n + 1)
    theta[0], omega[0] = theta0, omega0
    first, end, amplitude = pulse_steps(pulse)
    integral = 0.0
    for k in range(n):
        d[k] = amplitude if first <= k < end else 0.0
        u[k], integral = pid(gains, integral, theta[k], omega[k], plant["torque_limit"])
        theta[k + 1], omega[k + 1] = rk4_step(theta[k], omega[k], u[k], d[k], plant)
    u[n], d[n] = u[n - 1], d[n - 1]            # last entry repeats the last interval
    return {"t": np.arange(n + 1) * DT, "theta": theta, "omega": omega, "u": u, "d": d,
            "e": wrap(theta - np.pi)}


# ---- Control metrics (thesis Sec. 3.4) ----------------------------------------------
def settling_time(t, e, omega, start=None):
    """First time after which |e| <= 0.05 rad and |omega| <= 0.1 rad/s at every later
    sample, with at least 1 s left; NaN if never. With `start`, search from that time."""
    s = P["metrics"]
    inside = (np.abs(e) <= s["angle_band"]) & (np.abs(omega) <= s["omega_band"])
    outside = np.flatnonzero(~inside)
    first = int(outside[-1] + 1) if len(outside) else 0
    if start is not None:
        first = max(first, int(np.searchsorted(t, start - s["time_atol"])))
    if first < len(t) and t[-1] - t[first] + s["time_atol"] >= s["dwell"]:
        return float(t[first])
    return math.nan


def control_metrics(sim, umax, pulse=None):
    """RMSE, IAE, effort, saturation, settling and recovery time of one simulation.
    It succeeds if it settles. A non-finite value is a numerical failure."""
    t, e, omega = sim["t"], sim["e"], sim["omega"]
    u = sim["u"][:-1]                          # the applied torques
    h = np.diff(t)                             # interval lengths
    m = {"rmse": math.nan, "iae": math.nan, "effort": math.nan, "saturation": math.nan,
         "settling": math.nan, "recovery": math.nan, "numerical_failed": 0, "success": 0}
    finite = np.isfinite(sim["theta"]).all() and np.isfinite(omega).all()
    if not (finite and np.isfinite(u).all()):
        m["numerical_failed"] = 1
        return m
    abs_e = np.abs(e)
    atol = P["metrics"]["saturation_atol"]
    saturated = np.isclose(np.abs(u), umax, atol=atol, rtol=0.0)   # actuator at its limit
    m["rmse"] = float(np.sqrt(np.mean(e**2)))                      # Eq. 3.5
    m["iae"] = float(np.sum((abs_e[:-1] + abs_e[1:]) * 0.5 * h))   # Eq. 3.6, trapezoid
    m["effort"] = float(np.sum(u**2 * h))                          # Eq. 3.7
    m["saturation"] = float(np.sum(h[saturated]) / np.sum(h))      # Eq. 3.8: at limit
    m["settling"] = settling_time(t, e, omega)
    if pulse is not None:                      # recovery time, counted from pulse end
        pulse_end = pulse_steps(pulse)[1] * DT
        recovered_at = settling_time(t, e, omega, start=pulse_end)
        if math.isfinite(recovered_at):
            m["recovery"] = max(0.0, recovered_at - pulse_end)
    m["success"] = int(math.isfinite(m["settling"]))
    return m


# ---- Helpers for CSV files and for the numbers quoted in the text --------------------
def write_csv(path, rows):
    """Write a list of dicts as a CSV file, one column per key. NaN is written as NA."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            cells = {}
            for key, value in row.items():
                missing = isinstance(value, float) and math.isnan(value)
                cells[key] = "NA" if missing else value
            writer.writerow(cells)


def write_table(name, rows):
    write_csv(f"out/tables/{name}.csv", rows)


def number(text):
    """Convert text to an int or a float when it is one (NA becomes NaN)."""
    if text == "NA":
        return math.nan
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read_csv(path):
    """Read a CSV file as a list of dicts; numbers become int or float."""
    rows = []
    with open(path) as f:
        for text_row in csv.DictReader(f):
            rows.append({key: number(text) for key, text in text_row.items()})
    return rows


def pick(rows, **where):
    """The rows whose columns have the given values."""
    found = []
    for row in rows:
        if all(row[key] == value for key, value in where.items()):
            found.append(row)
    return found


def one(rows, **where):
    """The single row with the given column values."""
    found = pick(rows, **where)
    if len(found) != 1:
        raise ValueError(f"found {len(found)} rows for {where}, expected 1")
    return found[0]


def say(item, value):
    """Print a number or fact quoted in the thesis text and keep it for the text CSV."""
    if isinstance(value, (list, tuple, set)):
        value = ", ".join(str(v) for v in value)
    print(f"{item}: {value}")
    FACTS.append({"item": item, "value": value})


def percent(name, reference, value):
    """Percent change from reference to value (negative: lower), as quoted in the text."""
    change = 100 * (value - reference) / reference
    shown = Decimal(change).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    # half-up rounding to two decimals (thesis Sec. 5.1 convention)
    say(f"percent {name}", f"{shown} (from {reference:.6g} to {value:.6g})")


def order(values):
    """The names of a {name: value} dict from the lowest to the highest value; names with
    exactly equal values are joined by " = "."""
    pairs = sorted((value, name) for name, value in values.items())
    text = pairs[0][1]
    for (before, _), (value, name) in zip(pairs, pairs[1:]):
        text += (" = " if value == before else " < ") + name
    return text
