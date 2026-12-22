"""Re-evaluate the one Fig. 6 control point that missed p = 0.90 in the first calibration
(constant drive, drive duration 30 simulation units = 13.4 t0, release interval doubled).
Result: data/exp6_release_2.0_constant_tau30_recal.csv.
Usage, from the repository root:  python code/recal_release_constant.py
"""
import os, sys
from pathlib import Path
HERE = Path(os.path.abspath(__file__)).parent
OUT = HERE.parent / "runs" / "recal_release_constant"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["MEMORY_THERMO_OUTPUT"] = str(OUT)
sys.path.insert(0, str(HERE))
import protocol_shapes_no_extra_readout_COLAB as ps
ps.DATA = OUT; ps.FIG = OUT; ps.LOG = OUT / "run.log"
ps.ISO_RELEASE = 2.0
print("lam_max,p_success,p_success_sd,Q_mean,Q_mean_sd")
for lam in (1.44, 1.47, 1.50):
    r = ps.batched_shape_protocol("constant", 30.0, lam, 6, 3000, tag=f"recal_{lam}")
    print(f"{lam:.2f},{r['p_success']:.4f},{r['p_success_sd']:.4f},{r['Q_mean']:.3f},{r['Q_mean_sd']:.3f}", flush=True)
