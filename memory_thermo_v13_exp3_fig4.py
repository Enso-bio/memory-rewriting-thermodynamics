# =============================================================
# EXPERIMENT 3 + FIGURE 4 ONLY  --  extract of memory_thermo_v13_COLAB.py
# Memory rewriting finite-time thermodynamics
# Runs the matched-reliability (p=0.90) barrier sweep and writes
#   data/exp3_barrier_lifetime.csv
#   data/tuning_exp3_barrier.csv
#   figures/fig4_barrier_lifetime.png / .pdf
# The model, integrator, seeding, tuning, CSV and plotting functions are
# copied unchanged from the full script, so a run in the same mode reproduces
# the Experiment 3 numbers of the full pipeline exactly.
# Differences from the full script:
#   - only Experiment 3 and Figure 4 are run; nothing else is regenerated
#   - no SMOKE mode (the full script never runs Experiment 3 in that mode)
#   - logs to run_exp3_fig4.log, leaving the full pipeline's run.log untouched
# =============================================================

import os
import csv
import zlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from joblib import Parallel, delayed
    HAVE_JOBLIB = True
except Exception:
    HAVE_JOBLIB = False
    Parallel = delayed = None

try:
    from IPython import get_ipython
    from IPython.display import display, Image
    IN_COLAB_OR_NOTEBOOK = get_ipython() is not None
except Exception:
    IN_COLAB_OR_NOTEBOOK = False

# -----------------------------
# CONFIGURATION
# -----------------------------
# Full archival production run by default.
#   MEMORY_THERMO_FAST=1  : reduced run for debugging (not archival)
# The manuscript must use the default full mode with the variable unset.
FAST_MODE = os.environ.get("MEMORY_THERMO_FAST", "0") == "1"

# Notebook/Colab-safe working directory.
# Intentionally uses only the current working directory: safe to paste into a notebook cell.
SCRIPT_DIR = os.getcwd()

# Same output folder as the full script: the Experiment 3 CSVs and Figure 4
# written there by a full run are overwritten in place.
DEFAULT_BASE = os.path.join(SCRIPT_DIR, "memory_thermo_v13_outputs")
BASE = os.environ.get("MEMORY_THERMO_OUTPUT", DEFAULT_BASE)
DATA = os.path.join(BASE, "data")
FIG = os.path.join(BASE, "figures")
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

RNG_SEED = 20260607

# Multi-core execution is applied only across independent replicate ensembles.
# The numerical update inside each ensemble remains vectorized NumPy, which keeps
# the random streams explicit and reproducible. Set MEMORY_THERMO_NJOBS=1 to disable.
N_JOBS = int(os.environ.get("MEMORY_THERMO_NJOBS", "-1"))
USE_PARALLEL = HAVE_JOBLIB and N_JOBS != 1

if FAST_MODE:
    N_ENS = 1600
    REPS = 4
    DT = 5.0e-3
else:
    N_ENS = 3000
    REPS = 6
    DT = 3.0e-3

LOG_PATH = os.path.join(BASE, "run_exp3_fig4.log")

def reset_log():
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("Memory writing simulation run log (v13, Experiment 3 / Figure 4 only)\n")

def log(msg):
    print(msg)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")

# -----------------------------
# REPRODUCIBLE INDEPENDENT SEEDS  (fix #6)
# -----------------------------
def seed_from(tag, rep=0):
    """Stable, collision-free seed from an arbitrary tag + replicate index."""
    base = zlib.crc32(str(tag).encode("utf-8")) & 0xFFFFFFFF
    ss = np.random.SeedSequence([RNG_SEED, base, int(rep)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])

# -----------------------------
# CORE MODEL
# -----------------------------
def U(w, a, b, lam):
    return a * (w * w - b * b) ** 2 - lam * w

def Uprime(w, a, b, lam):
    return 4.0 * a * w * (w * w - b * b) - lam

def write_protocol(lam_max, tau, n_steps):
    """Triangular pulse 0 -> lam_max -> 0."""
    t = np.linspace(0.0, tau, n_steps + 1)
    half = n_steps // 2
    lam = np.empty(n_steps + 1)
    lam[:half + 1] = np.linspace(0.0, lam_max, half + 1)
    lam[half:] = np.linspace(lam_max, 0.0, n_steps + 1 - half)
    return t, lam

def initialize_w(rng, n_ens, a, b, kT=1.0, start="left"):
    """V16: sample the Boltzmann distribution of the zero-control potential.

    "mix" gives the global equilibrium over both wells; "left"/"right" give the
    equilibrium distribution restricted to that well. Up to V15 the start was a
    harmonic Gaussian cloud, which is slightly out of equilibrium.
    """
    wmax = np.sqrt(b * b + np.sqrt(40.0 * kT / a))      # U(wmax) = 40 kT
    lo, hi = {"mix": (-wmax, wmax), "right": (0.0, wmax)}.get(start, (-wmax, 0.0))
    grid = np.linspace(lo, hi, 20001)
    pdf = np.exp(-a * (grid * grid - b * b) ** 2 / kT)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]))])
    return np.interp(rng.random(n_ens), cdf / cdf[-1], grid)

# -----------------------------
# SINGLE WRITE ENSEMBLE  (midpoint / Stratonovich work, fix #4)
# -----------------------------
def run_write_ensemble(a=1.5, b=1.0, lam_max=4.0, tau=10.0, n_ens=N_ENS, dt=DT,
                       kT=1.0, mu=1.0, seed=0, start="left", return_final=False):
    rng = np.random.default_rng(seed)

    n_steps = max(2, int(round(tau / dt)))
    if n_steps % 2 == 1:
        n_steps += 1

    _, lam = write_protocol(lam_max, tau, n_steps)
    dlam = np.diff(lam)

    w = initialize_w(rng, n_ens, a, b, kT=kT, start=start)
    U_initial = U(w, a, b, lam[0])
    W = np.zeros(n_ens)
    sqrt2 = np.sqrt(2.0 * mu * kT * dt)

    for k in range(n_steps):
        force = -Uprime(w, a, b, lam[k])
        w_next = w + mu * force * dt + sqrt2 * rng.standard_normal(n_ens)
        W += -0.5 * (w + w_next) * dlam[k]          # Stratonovich (midpoint) work = Eq.(5)
        w = w_next

    U_final = U(w, a, b, lam[-1])
    dU = U_final - U_initial
    Q = W - dU
    success = w > 0.0

    out = {
        "a": float(a), "b": float(b), "lam_max": float(lam_max), "tau": float(tau),
        "n_ens": int(n_ens), "dt": float(dt), "barrier": float(a * b ** 4),
        "p_success": float(success.mean()),
        "W_mean": float(W.mean()), "Q_mean": float(Q.mean()),
        "dU_mean": float(dU.mean()),
        "W_sem": float(W.std(ddof=1) / np.sqrt(n_ens)),
        "Q_sem": float(Q.std(ddof=1) / np.sqrt(n_ens)),
        "dU_sem": float(dU.std(ddof=1) / np.sqrt(n_ens)),
        "W_succ": float(W[success].mean()) if success.any() else np.nan,
        "Q_succ": float(Q[success].mean()) if success.any() else np.nan,
    }
    if return_final:
        out["w_final"] = w
        out["W_array"] = W
        out["Q_array"] = Q
        out["dU_array"] = dU
    return out

def batched_write(reps=REPS, tag="", **kwargs):
    seeds = [seed_from(("write", tag, kwargs.get("a"), kwargs.get("lam_max"),
                        kwargs.get("tau"), kwargs.get("start")), r) for r in range(reps)]
    if USE_PARALLEL and reps > 1:
        rows = Parallel(n_jobs=N_JOBS, prefer="processes")(
            delayed(run_write_ensemble)(seed=sd, **kwargs) for sd in seeds
        )
    else:
        rows = [run_write_ensemble(seed=sd, **kwargs) for sd in seeds]
    out = {}
    for key in ["p_success", "W_mean", "Q_mean", "dU_mean", "W_succ", "Q_succ"]:
        vals = np.array([x[key] for x in rows], dtype=float)
        out[key] = float(np.nanmean(vals))
        out[key + "_sd"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
    out["a"] = kwargs.get("a", 1.5)
    out["barrier"] = kwargs.get("a", 1.5) * kwargs.get("b", 1.0) ** 4
    out["lam_max"] = kwargs.get("lam_max", np.nan)
    out["tau"] = kwargs.get("tau", np.nan)
    return out

# -----------------------------
# RELIABILITY TUNING  -- used by fix #2
# -----------------------------
def _monotone_target_lambda(records, target):
    """Interpolate a target on an empirically monotone reliability curve."""
    records = sorted(records, key=lambda r: r["lam_max"])
    lams = np.array([r["lam_max"] for r in records], dtype=float)
    ps = np.array([r["p_success"] for r in records], dtype=float)
    ps_mono = np.maximum.accumulate(ps)
    if not (ps_mono[0] <= target <= ps_mono[-1]):
        return np.nan
    unique_p, unique_idx = np.unique(ps_mono, return_index=True)
    if len(unique_p) < 2:
        return np.nan
    return float(np.interp(target, unique_p, lams[unique_idx]))


def tune_write_validated(a, b, tau, target, lam_grid, tag, start="left",
                         tolerance=0.006):
    """Tune on dedicated streams, then evaluate once on independent streams.

    The returned final batch is never used to choose lambda.  The accompanying
    records preserve every coarse/local/calibration point for auditability.
    """
    records = []

    def measure(lm, phase, reps, n_ens):
        r = batched_write(reps=reps, tag=f"{tag}_{phase}_{lm:.8f}",
                          a=a, b=b, lam_max=float(lm), tau=tau,
                          n_ens=n_ens, dt=DT, start=start)
        records.append({
            "tag": tag, "phase": phase, "a": float(a), "b": float(b),
            "tau": float(tau), "target": float(target),
            "lam_max": float(lm), "p_success": r["p_success"],
            "p_success_sd": r["p_success_sd"], "Q_mean": r["Q_mean"],
            "Q_mean_sd": r["Q_mean_sd"], "W_mean": r["W_mean"],
            "reps": int(reps), "n_ens": int(n_ens),
        })
        return r

    coarse = []
    coarse_n = 700 if FAST_MODE else 1000
    for lm in lam_grid:
        r = measure(float(lm), "coarse", 1, coarse_n)
        coarse.append(records[-1])
    lam_star = _monotone_target_lambda(coarse, target)
    if not np.isfinite(lam_star):
        return np.nan, None, records

    lams = np.asarray(lam_grid, dtype=float)
    j = int(np.searchsorted(lams, lam_star))
    lo = lams[max(0, j - 2)]
    hi = lams[min(len(lams) - 1, j + 2)]
    local_reps = 2 if FAST_MODE else 3
    local_n = 900 if FAST_MODE else 1700
    local = []
    for lm in np.linspace(lo, hi, 9):
        measure(float(lm), "local", local_reps, local_n)
        local.append(records[-1])
    candidate = _monotone_target_lambda(local, target)
    if np.isfinite(candidate):
        lam_star = candidate

    # Three calibration measurements are allowed, all still part of tuning.
    cal_reps = 3 if FAST_MODE else 4
    cal_n = 1200 if FAST_MODE else 2200
    for attempt in range(3):
        cal = measure(lam_star, f"calibration_{attempt+1}", cal_reps, cal_n)
        if abs(cal["p_success"] - target) <= tolerance / 2:
            break
        combined = sorted(coarse + local + [records[-1]], key=lambda r: r["lam_max"])
        x = np.array([r["lam_max"] for r in combined])
        y = np.maximum.accumulate(np.array([r["p_success"] for r in combined]))
        k = int(np.argmin(np.abs(x - lam_star)))
        ka, kb = max(0, k - 3), min(len(x) - 1, k + 3)
        slope = (y[kb] - y[ka]) / (x[kb] - x[ka]) if x[kb] > x[ka] else np.nan
        if not np.isfinite(slope) or slope <= 0.005:
            slope = 0.02
        correction = np.clip((target - cal["p_success"]) / slope,
                             -(hi - lo), hi - lo)
        lam_star = float(np.clip(lam_star + correction, lams[0], lams[-1]))

    final = batched_write(reps=REPS, tag=f"{tag}_independent_final",
                          a=a, b=b, lam_max=lam_star, tau=tau,
                          n_ens=N_ENS, dt=DT, start=start)
    if abs(final["p_success"] - target) > tolerance:
        log(f"  WARNING {tag}: independent p={final['p_success']:.4f} "
            f"outside target {target:.3f} +/- {tolerance:.3f}")
    return lam_star, final, records

# -----------------------------
# CSV helpers
# -----------------------------
def dump_csv(filename, rows, fields):
    path = os.path.join(DATA, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})
    log(f"Wrote {path} ({len(rows)} rows)")

def load_csv(filename):
    with open(os.path.join(DATA, filename), encoding="utf-8") as f:
        return list(csv.DictReader(f))

def col(rows, key):
    return np.array([float(r[key]) if str(r[key]) not in ("", "None", "nan") else np.nan for r in rows])

# -----------------------------
# EXPERIMENT 3  barrier / lifetime  --  MATCHED RELIABILITY (fix #2)
# -----------------------------
A_GRID = np.linspace(0.5, 14.0, 12)
# V16: wider control grid, so the lowest and highest barriers are bracketed
LAM_GRID = np.linspace(1.0, 22.0, 29)

def exp3_barrier():
    log("== Experiment 3: barrier vs lifetime/write cost (matched reliability p=0.90) ==")
    a_grid = A_GRID
    lam_grid = LAM_GRID
    tau = 12.0
    target = 0.90
    rows = []
    tuning_rows = []
    for a in a_grid:
        lam_star, r, audit = tune_write_validated(
            a=float(a), b=1.0, tau=tau, target=target,
            lam_grid=lam_grid, tag=f"exp3_a{a:.3f}", start="left")
        tuning_rows.extend(audit)
        if not np.isfinite(lam_star) or r is None:
            log(f"  a={a:.2f}: 90% not reached within lam grid -> skipped")
            continue
        if abs(r["p_success"] - target) > 0.008:
            log(f"  a={a:.2f}: independent p={r['p_success']:.3f} is not matched "
                "within +/-0.008 -> excluded from Fig. 3")
            continue
        r["a"] = float(a)
        r["barrier"] = float(a * 1.0 ** 4)
        r["lam_star"] = float(lam_star)
        r["tau_life_proxy"] = float(np.exp(r["barrier"]))
        rows.append(r)
        log(f"  a={a:.2f} barrier={r['barrier']:.2f}  lam*={lam_star:.3f}  "
            f"p={r['p_success']:.3f}  Q={r['Q_mean']:.2f}")
    dump_csv("exp3_barrier_lifetime.csv", rows,
             ["a", "barrier", "lam_star", "tau_life_proxy", "p_success", "p_success_sd",
              "W_mean", "W_mean_sd", "Q_mean", "Q_mean_sd", "dU_mean", "dU_mean_sd"])
    dump_csv("tuning_exp3_barrier.csv", tuning_rows,
             ["tag", "phase", "a", "b", "tau", "target", "lam_max",
              "p_success", "p_success_sd", "Q_mean", "Q_mean_sd", "W_mean",
              "reps", "n_ens"])
    if len(rows) >= 2:
        Qs = np.array([r["Q_mean"] for r in rows])
        life = np.array([r["tau_life_proxy"] for r in rows])
        log(f"  >>> FIG3 (matched p=0.90): barrier {rows[0]['barrier']:.2f}->{rows[-1]['barrier']:.2f} kT | "
            f"Q changes {Qs[-1]/Qs[0]:.2f}x ({Qs[0]:.2f}->{Qs[-1]:.2f} kT) | "
            f"lifetime grows {life[-1]/life[0]:.1f}x")

# -----------------------------
# FIGURE 4
# -----------------------------
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "figure.dpi": 140, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "font.family": "DejaVu Sans",
})
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#444444"]

def savefig(fig, name):
    png = os.path.join(FIG, name + ".png")
    fig.tight_layout()
    fig.savefig(png)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    return png

def make_fig4_barrier():
    rows = sorted(load_csv("exp3_barrier_lifetime.csv"), key=lambda r: float(r["barrier"]))
    B = col(rows, "barrier"); life = col(rows, "tau_life_proxy")
    Q = col(rows, "Q_mean"); Qs = col(rows, "Q_mean_sd"); p = col(rows, "p_success")
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.semilogy(B, life, marker="o", ms=4, lw=1.8, color=C[2])
    ax.set_xlabel(r"barrier height $\Delta U$ ($k_BT$)")
    ax.set_ylabel(r"Kramers lifetime proxy $\tau_{life}$", color=C[2]); ax.tick_params(axis="y", labelcolor=C[2])
    ax2 = ax.twinx(); ax2.grid(False)
    ax2.errorbar(B, Q, yerr=Qs, marker="s", ms=4, lw=1.8, color=C[1], capsize=2)
    ax2.set_ylabel(r"write heat near $p=0.90$ ($k_BT$)", color=C[1])
    ax2.tick_params(axis="y", labelcolor=C[1]); ax2.spines["right"].set_visible(True)
    ax.set_title(f"Barrier separates retention from writing heat\n"
                 f"(independent p range {np.nanmin(p):.3f}-{np.nanmax(p):.3f})")
    return savefig(fig, "fig4_barrier_lifetime")

# -----------------------------
# RUN EXPERIMENT 3 + FIGURE 4
# -----------------------------
def run_exp3_fig4():
    reset_log()
    log(f"Output folder: {BASE}")
    log(f"FAST_MODE={FAST_MODE}, N_ENS={N_ENS}, "
        f"REPS={REPS}, DT={DT}, Joblib={HAVE_JOBLIB}, N_JOBS={N_JOBS}")
    exp3_barrier()
    fig_path = make_fig4_barrier()
    log(f"Wrote {fig_path}")
    log("EXPERIMENT 3 / FIGURE 4 DONE.")
    if IN_COLAB_OR_NOTEBOOK:
        display(Image(filename=fig_path))
    return fig_path

if __name__ == "__main__":
    fig_path = run_exp3_fig4()
    print("\nFinished. Figure 4 in:", fig_path)
