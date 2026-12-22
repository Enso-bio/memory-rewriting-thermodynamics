# The energetic cost of writing a bistable memory in finite time

Code and data for the paper by Enso O. Torres Alegre and Mark C. W. van Rossum.

A memory is modelled as an overdamped coordinate in a double-well potential,
U(w) = a (w² − b²)² − λ(t) w, and the work and heat of writing it are computed
with stochastic thermodynamics, from Euler–Maruyama trajectories and from a
Fokker–Planck solver.

## Requirements

Python 3.12 with the packages in `requirements.txt`:

    pip install -r requirements.txt

## Quick reproduction (about one minute)

The simulation results are included in `data/`. From the repository root:

    python code/make_figures.py      # the six figures -> figures/
    python code/values_v17.py        # numbers quoted in the text -> generated_values.tex
    python code/values_v18.py
    python code/values_v19.py
    python code/values_v22.py

`generated_values.tex` contains every number quoted in the paper as a LaTeX macro.
The four `values_*.py` scripts must be run in this order; each one rewrites its own
block of the file.

## Full simulations

The simulations take from minutes to several hours each. They write to `runs/`
(trajectory jobs) or directly to `data/` (Fokker–Planck jobs).

| Figure | Script | Output in `data/` |
|---|---|---|
| Fig. 1 | `make_figures.py` (small illustrative ensemble, fixed seed) | — |
| Fig. 2 | `run_v16.py fig2`, `run_v16.py fig2_a6` | `exp1b_overwrite_reliability_cost.csv`, `exp1b_target_summary.csv`, `exp1b_target_summary_a6.csv` |
| | `bounds_and_checks.py` | `finite_time_bounds.csv`, `time_symmetric_bound.csv` |
| | `round3_runs.py` (barrier ten times higher) | `round3_runs.csv` |
| Fig. 3 | `run_v16.py barrier` | `exp3_barrier_lifetime.csv` |
| | `round3_runs.py` (writes of 2 t0) | `round3_runs.csv` |
| | `tilt_theory.py` (simple estimate, Eq. 17) | `tilt_theory.csv` |
| Fig. 4 | `barrier_control.py barrier`, `barrier_control.py duration`, `barrier_control.py mc` | `barrier_control_vs_barrier.csv`, `barrier_control_vs_duration.csv`, `barrier_control_mc_check.csv` |
| | `round3_runs.py` (reliability scan) | `round3_runs.csv` |
| | `barrier_control_opt.py`, `tilt_only_opt.py` (optimized protocols, text only) | `barrier_control_opt.csv`, `tilt_only_opt.csv` |
| Fig. 5 | `three_state_matched.py` | `three_state_matched.csv` |
| | `three_state_v15.py` (Euler–Maruyama checks) | `three_state_v15.csv`, `two_state_v15.csv` |
| Fig. 6 | `run_v16.py shapes`, `run_v16.py shapes_long` | `exp6_protocol_isosuccess.csv`, `exp6_protocol_isosuccess_long.csv` |
| | `run_v16.py release_0.5`, `run_v16.py release_2.0`, `run_v16.py tri_total` (controls in the Methods) | `exp6_release_0.5.csv`, `exp6_release_2.0.csv`, `exp6_triangular_total.csv` |
| | `recal_release_constant.py` (recalibration of one point, see below) | `exp6_release_2.0_constant_tau30_recal.csv` |
| Discussion | `energy_budget_v17.py` (protein-synthesis estimate) | `energy_budget_v17.csv` |
| Methods | `retention_check.py` | `retention_check.csv` |

The trajectory jobs of `run_v16.py` write to `runs/<job>/data`; the files used for
the figures are copies of those outputs in `data/` (the mapping is listed at the top
of `run_v16.py`). The calibration sweeps of these jobs are in `data/calibration_sweeps/`.

`fp_solver.py` is the Fokker–Planck solver used by the other scripts;
`validate_fp_solver.py` compares it with known results.

## Conventions

- Units: b = μ = k_BT = 1, so time is measured in t0 = b²/(μ k_BT) and the control in
  k_BT/b, except in the protocol-shape runs (Fig. 6, files `exp6_*`).
- The protocol-shape runs use a = 1 and b = 5^(1/4) (barrier 5 k_BT). There, the column
  `tau` is the drive duration in simulation units: divide by √5 to obtain it in t0.
- In `exp3_barrier_lifetime.csv` the lifetime column is an exponential proxy; Fig. 3 uses
  the mean first-passage time computed by `fp_solver.escape_time`.
- In `exp6_release_2.0.csv` the constant drive at `tau = 30` missed the target
  reliability (p = 0.857). It was recalibrated with `recal_release_constant.py`
  (p = 0.90, heat 3.85 k_BT); the original row is kept.
- Heat and work are in units of k_BT. Error bars are standard deviations across six
  independent batches of trajectories.
