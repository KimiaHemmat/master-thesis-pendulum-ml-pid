# Nonlinear Pendulum Control and ML-Based State Prediction

Code and simulation benchmarks for my Master's thesis:  
**"Comparative Study of Classical, Machine-Learning-Augmented, and Deep-Learning-Based Methods for Nonlinear Dynamic Systems."**

This repository implements a torque-actuated nonlinear pendulum simulation benchmark comparing **Manual PID** tuning against **Bayesian-Optimized PID (BO-PID)** controllers, alongside machine learning and deep learning models for state prediction.

---

## Repository Structure

* `pendulum.py` — Core physics and numerical simulation model of the torque-actuated nonlinear pendulum.
* `params.json` — Physical parameters, torque limits, and optimization configurations.
* `cases.json` — Definition of the 135 test cases (training starts, diagnostics, illustrative cases, and robustness grid variants covering mass, damping, and disturbance pulses).
* `01_tune_pid.py` — PID controller tuning (manual baseline and Bayesian optimization).
* `02_controller_cases.py` — Simulates every controller design across all 135 test cases and records performance metrics.
* `03_make_data.py` — Generates datasets from simulation trajectories for ML/DL training and evaluation.
* `04_fit_and_predict.py` — Trains and evaluates prediction models (SVR, MLP, Random Forest, Polynomial Ridge Regression).
* `05_prediction_tables.py` — Compiles quantitative prediction accuracy tables.
* `06_figures.py` — Generates core simulation and analysis plots.
* `07_thesis_figures.py` — Generates the final publication-ready figures used in the thesis.
* `requirements.txt` — Pinned Python dependencies for reproducibility.

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/KimiaHemmat/master-thesis-pendulum-ml-pid.git
cd master-thesis-pendulum-ml-pid
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Benchmark Pipeline
Execute the scripts in numerical order to reproduce the simulation runs, datasets, tables, and figures:

```bash
python 01_tune_pid.py
python 02_controller_cases.py
python 03_make_data.py
python 04_fit_and_predict.py
python 05_prediction_tables.py
python 06_figures.py
python 07_thesis_figures.py
```

All generated CSVs, tables, and figures will be saved in the `out/` directory.

---

## How to Cite

If you use this code in your work, please cite it as:

> Hemmat, K. (2027). *Nonlinear Pendulum Control and ML-Based State Prediction* [Code]. GitHub. https://github.com/KimiaHemmat/master-thesis-pendulum-ml-pid

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Author

**Kimia Hemmat** — Automation & Control Engineering, Machine Learning, Biotechnology

Portfolio: https://kimiahemmat.github.io
