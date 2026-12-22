"""V16 reruns of the two-state simulations, all starting from equilibrium.

The calibration and independent evaluation are those of the original code; only
the initial ensemble (see initialize_w), the list of durations and the control
grids differ.  Usage, from the repository root:

  python code/run_v16.py fig2          # Fig. 2, a = 1.5, tau = 0.01 ... 80 t0
  python code/run_v16.py fig2_a6       # same sweep at a = 6 (separates t0 from tau_well)
  python code/run_v16.py barrier       # Fig. 3, barriers 0.5 ... 14 kT
  python code/run_v16.py shapes        # Fig. 6, drives 1.3 ... 13 t0
  python code/run_v16.py shapes_long   # Fig. 6, drives 20 ... 160 t0
  python code/run_v16.py release_0.5   # Fig. 6 grid, release interval halved
  python code/run_v16.py release_2.0   # Fig. 6 grid, release interval doubled
  python code/run_v16.py tri_total     # triangular pulse spanning drive + release

Each job writes to runs/<job>/data.  The files used by make_figures.py are copies in data/:
  fig2        exp1b_overwrite_reliability_cost.csv, exp1b_target_summary.csv
  fig2_a6     exp1b_target_summary.csv              -> exp1b_target_summary_a6.csv
  barrier     exp3_barrier_lifetime.csv
  shapes      exp6_protocol_isosuccess_no_readout.csv -> exp6_protocol_isosuccess.csv
  shapes_long exp6_protocol_isosuccess_no_readout.csv -> exp6_protocol_isosuccess_long.csv
  release_x   exp6_protocol_isosuccess_no_readout.csv -> exp6_release_x.csv
  tri_total   exp6_protocol_isosuccess_no_readout.csv -> exp6_triangular_total.csv
The calibration sweeps (tuning_*.csv) are kept in data/calibration_sweeps/.
"""
import os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
job = sys.argv[1]
out = HERE.parent / "runs" / job
(out / "data").mkdir(parents=True, exist_ok=True)
os.environ["MEMORY_THERMO_OUTPUT"] = str(out)
sys.path.insert(0, str(HERE))
t_start = time.time()

if job in ("fig2", "fig2_a6"):
    import memory_thermo_v13_COLAB as eng
    if job == "fig2":
        grids = dict(eng.EXP1_TAU_LAMS)
        grids.update({20.0: np.geomspace(1.0, 120.0, 16),
                      40.0: np.geomspace(1.0, 200.0, 16),
                      80.0: np.geomspace(1.0, 400.0, 16)})
    else:
        A = 6.0
        orig = eng.batched_write
        eng.batched_write = lambda reps=eng.REPS, tag="", **kw: orig(reps=reps, tag=f"a6_{tag}", **{**kw, "a": A})
        tops = {0.01: 400, 0.03: 200, 0.1: 100, 0.3: 60, 1.0: 40, 2.0: 40, 5.0: 40, 10.0: 40}
        grids = {t: np.geomspace(1.0, top, 16) for t, top in tops.items()}
    eng.EXP1_TAU_LAMS = grids
    eng.reset_log()
    eng.exp1b_overwrite()

elif job == "barrier":
    import memory_thermo_v13_exp3_fig4 as e3
    e3.reset_log()
    e3.exp3_barrier()

else:
    import protocol_shapes_no_extra_readout_COLAB as ps
    ps.DATA = out / "data"; ps.FIG = out / "figures"; ps.LOG = out / "run.log"
    ps.FIG.mkdir(exist_ok=True)
    t0 = ps.ISO_B ** 2
    if job == "shapes":
        pass
    elif job == "shapes_long":
        ps.ISO_TAUS = np.array([20.0, 40.0, 80.0, 160.0]) * t0
        ps.ISO_LAMS = np.geomspace(0.3, 30.0, 24)
    elif job.startswith("release_"):
        ps.ISO_RELEASE = float(job.split("_")[1])
    elif job == "tri_total":
        # Triangular pulse over the whole interval (drive + release): no unbiased wait.
        ps.ISO_SHAPES = ["triangular"]
        ps.ISO_TAUS = ps.ISO_TAUS + ps.ISO_RELEASE
        ps.ISO_RELEASE = 2 * ps.DT
    else:
        raise SystemExit(f"unknown job {job}")
    ps.reset_log()
    ps.log(f"job={job} taus={np.round(ps.ISO_TAUS, 3).tolist()} release={ps.ISO_RELEASE}")
    ps.exp6_protocol_shapes_no_readout()

print(f"{job} done in {(time.time() - t_start) / 60:.1f} min", flush=True)
