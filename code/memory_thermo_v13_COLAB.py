# =============================================================
# ALL-IN-ONE CODE  --  v13 COLAB/NOTEBOOK SAFE
# Memory rewriting finite-time thermodynamics
# Fixes integrated:
#   #1 simulation <-> feasibility bridge (excess in Joules)
#   #2 barrier experiment at MATCHED reliability (p=0.90)
#   #3 cascade reports dissipated heat Q = W - dU (not just work)
#   #4 Stratonovich (midpoint) work = Eq.(5) + dt-convergence check
#   #6 independent, reproducible seeds via SeedSequence
# Generates simulations, CSVs, figures, sensitivity, and an energy ladder.
# v7 fixes: strict matched-reliability cascade, all-attempt iso-success
# heat as the main protocol-shape metric, and local paths next to this file.
# v8 fixes: Figure 1 compares dissipated heat Q, not W, with the GLB;
# separates simulated model heat from true excess above an ideal bound; adds
# a cautious electronic-memory write-energy bracket to the feasibility ladder.
# v9: archival/full run with FAST_MODE=False.
# v10: independent tuning/evaluation, post-release protocol comparison,
#      consistent heat accounting, rate-based neural signaling baseline,
#      generated LaTeX values, provenance metadata, and clean contact sheet.
# v13: fusion of the validated V12 analysis with van Rossum's revised framing.
#      Adds a conceptual model/protocol figure, relaxation-normalized plotting,
#      optional multi-core execution via Joblib, explicit drive-rate bookkeeping,
#      and retains the validated Q=W-dU thermodynamic accounting and adaptive dt.
# =============================================================

import os
import csv
import json
import zlib
import sys
import hashlib
import platform
import shutil
from datetime import datetime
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
    from scipy.optimize import curve_fit
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

try:
    from IPython.display import display, Image
    IN_COLAB_OR_NOTEBOOK = True
except Exception:
    IN_COLAB_OR_NOTEBOOK = False

# -----------------------------
# CONFIGURATION
# -----------------------------
# Full archival production run by default.
#   MEMORY_THERMO_SMOKE=1 : quick core sanity check (Figs. 1-2 only; not a paper run)
#   MEMORY_THERMO_FAST=1  : reduced full pipeline for debugging (not archival)
# The manuscript must use the default full mode with both variables unset.
FAST_MODE = os.environ.get("MEMORY_THERMO_FAST", "0") == "1"
SMOKE_MODE = os.environ.get("MEMORY_THERMO_SMOKE", "0") == "1"

# Notebook/Colab-safe working directory.
# Intentionally uses only the current working directory: safe to paste into a notebook cell.
SCRIPT_PATH = None
SCRIPT_DIR = os.getcwd()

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

if SMOKE_MODE:
    N_ENS = 600
    REPS = 2
    DT = 6.0e-3
elif FAST_MODE:
    N_ENS = 1600
    REPS = 4
    DT = 5.0e-3
else:
    N_ENS = 3000
    REPS = 6
    DT = 3.0e-3

LOG_PATH = os.path.join(BASE, "run.log")

def reset_log():
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("Memory writing simulation run log (v13)\n")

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


def intrinsic_timescales(a=1.5, b=1.0, kT=1.0, mu=1.0):
    """Natural diffusive, intrawell, and zero-bias Kramers time scales.

    Let x=w/b, u=U/kT and s=t/t0 with t0=b^2/(mu*kT). Then the Langevin
    equation becomes dx=-du/dx ds + sqrt(2)dW_s. At lambda=0,
    U''(+-b)=8ab^2 and U''(0)=-4ab^2.

    tau_kramers is an overdamped zero-bias reference only; it is not the
    driven first-passage time under a tilted writing protocol.
    """
    t0 = b * b / (mu * kT)
    alpha = a * b**4 / kT
    tau_well = 1.0 / (8.0 * mu * a * b * b)
    pref = 2.0 * np.pi / (mu * np.sqrt((4.0 * a * b * b) * (8.0 * a * b * b)))
    tau_kramers = pref * np.exp(alpha)
    return {
        "t0": float(t0),
        "alpha": float(alpha),
        "tau_well": float(tau_well),
        "tau_well_over_t0": float(tau_well / t0),
        "tau_kramers": float(tau_kramers),
        "tau_kramers_over_t0": float(tau_kramers / t0),
        "tau_kramers_over_tau_well": float(tau_kramers / tau_well),
    }


def write_intrinsic_timescales():
    ts = intrinsic_timescales(a=1.5, b=1.0, kT=1.0, mu=1.0)
    dump_csv("intrinsic_timescales.csv", [ts],
             ["t0", "alpha", "tau_well", "tau_well_over_t0",
              "tau_kramers", "tau_kramers_over_t0",
              "tau_kramers_over_tau_well"])
    log("Intrinsic scales (Fig. 1 parameters): "
        f"t0={ts['t0']:.4g}, tau_well={ts['tau_well']:.5f} t0, "
        f"tau_K(0)={ts['tau_kramers']:.3f} t0")
    return ts


def adaptive_dt(tau, base_dt=DT, min_steps=400):
    """Use the production dt but resolve short protocols with >=min_steps."""
    return float(min(base_dt, float(tau) / float(min_steps)))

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

def _logistic(lam, k, lam0):
    z = np.clip(k * (lam - lam0), -60, 60)
    return 1.0 / (1.0 + np.exp(-z))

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
# RELIABILITY TUNING (logistic)  -- used by fix #2
# -----------------------------
def tune_lambda_for_p(a, b, tau, target, lam_grid, n_ens, dt, tag, start="left"):
    ps = []
    for j, lm in enumerate(lam_grid):
        r = run_write_ensemble(a=a, b=b, lam_max=float(lm), tau=tau,
                               n_ens=n_ens, dt=dt, seed=seed_from(("tune", tag, lm), 0), start=start)
        ps.append(r["p_success"])
    ps = np.array(ps)
    if HAVE_SCIPY and ps.min() < target < ps.max():
        try:
            p0 = [3.0, lam_grid[np.argmin(np.abs(ps - target))]]
            popt, _ = curve_fit(_logistic, lam_grid, ps, p0=p0, maxfev=20000,
                                bounds=([0.05, lam_grid[0] - 5], [200, lam_grid[-1] + 5]))
            k_fit, lam0_fit = popt
            return float(lam0_fit + np.log(target / (1 - target)) / k_fit)
        except Exception:
            pass
    if ps.min() <= target <= ps.max():
        return float(np.interp(target, ps, lam_grid))
    return np.nan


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
# CASCADE ENSEMBLE (standalone, midpoint work, returns Q too -- fix #3, #4)
# -----------------------------
def run_cascade_ensemble(a_low=0.8, a_high=3.0, b=1.0, lam_write=4.0, lam_latch=1.2,
                         tau_write=2.0, tau_cons=20.0, n_ens=N_ENS, dt=DT, seed=0):
    rng = np.random.default_rng(seed)
    sqrt2 = np.sqrt(2.0 * dt)

    # --- Stage 1: fast labile write at a_low, triangular lam 0->lam_write->0 ---
    n1 = max(2, int(round(tau_write / dt)))
    if n1 % 2 == 1:
        n1 += 1
    _, lam1 = write_protocol(lam_write, tau_write, n1)
    dlam1 = np.diff(lam1)

    w = initialize_w(rng, n_ens, a_low, b, start="left")
    U_init = U(w, a_low, b, lam1[0])              # a_low, lam=0
    W1 = np.zeros(n_ens)
    for k in range(n1):
        force = -Uprime(w, a_low, b, lam1[k])
        w_next = w + force * dt + sqrt2 * rng.standard_normal(n_ens)
        W1 += -0.5 * (w + w_next) * dlam1[k]
        w = w_next

    # --- Stage 2: stiffen a_low->a_high, weak latch lam 0->lam_latch->0 ---
    n2 = max(4, int(round(tau_cons / dt)))
    if n2 % 2 == 1:
        n2 += 1
    a_path = np.linspace(a_low, a_high, n2 + 1)
    _, lam2 = write_protocol(lam_latch, tau_cons, n2)
    da = np.diff(a_path)
    dlam2 = np.diff(lam2)

    W2 = np.zeros(n_ens)
    for k in range(n2):
        force = -(4.0 * a_path[k] * w * (w * w - b * b) - lam2[k])
        w_next = w + force * dt + sqrt2 * rng.standard_normal(n_ens)
        wavg = 0.5 * (w + w_next)
        # dW = (dU/da) da + (dU/dlam) dlam, both at the midpoint w
        W2 += (wavg * wavg - b * b) ** 2 * da[k] + (-wavg) * dlam2[k]
        w = w_next

    U_final = U(w, a_high, b, lam2[-1])           # a_high, lam=0
    W_total = W1 + W2
    dU = U_final - U_init
    Q_total = W_total - dU                          # dissipated heat (fix #3)
    success = w > 0.0

    return {
        "p_success": float(success.mean()),
        "W_mean": float(W_total.mean()),
        "Q_mean": float(Q_total.mean()),
        "dU_mean": float(dU.mean()),
        "W_stage1_mean": float(W1.mean()),
        "W_stage2_mean": float(W2.mean()),
        "barrier": float(a_high * b ** 4),
        "lam_write": float(lam_write), "lam_latch": float(lam_latch),
    }

def batched_cascade(reps=REPS, tag="", **kwargs):
    seeds = [seed_from(("cascade", tag, kwargs.get("lam_write"), kwargs.get("lam_latch")), r)
             for r in range(reps)]
    if USE_PARALLEL and reps > 1:
        rows = Parallel(n_jobs=N_JOBS, prefer="processes")(
            delayed(run_cascade_ensemble)(seed=sd, **kwargs) for sd in seeds
        )
    else:
        rows = [run_cascade_ensemble(seed=sd, **kwargs) for sd in seeds]
    out = {}
    for key in ["p_success", "W_mean", "Q_mean", "dU_mean", "W_stage1_mean", "W_stage2_mean"]:
        vals = np.array([x[key] for x in rows], dtype=float)
        out[key] = float(np.mean(vals))
        out[key + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    out["barrier"] = kwargs.get("a_high", 3.0) * kwargs.get("b", 1.0) ** 4
    out["lam_write"] = kwargs.get("lam_write", np.nan)
    out["lam_latch"] = kwargs.get("lam_latch", np.nan)
    return out

def tune_direct_for_target(target=0.85):
    lam_grid = np.linspace(2.0, 8.0, 25)
    lam_star = tune_lambda_for_p(a=3.0, b=1.0, tau=6.0, target=target,
                                 lam_grid=lam_grid, n_ens=1000, dt=DT,
                                 tag="exp4_direct_tune", start="left")
    if np.isfinite(lam_star):
        r = run_write_ensemble(a=3.0, b=1.0, lam_max=float(lam_star), tau=6.0,
                               n_ens=1200, dt=DT,
                               seed=seed_from(("tunedirect_final", lam_star), 0),
                               start="left")
        return (abs(r["p_success"] - target), float(lam_star), r["p_success"], r["W_mean"])

    cands = []
    for lam in lam_grid:
        r = run_write_ensemble(a=3.0, b=1.0, lam_max=float(lam), tau=6.0,
                               n_ens=1000, dt=DT,
                               seed=seed_from(("tunedirect_grid", lam), 0),
                               start="left")
        cands.append((abs(r["p_success"] - target), float(lam), r["p_success"], r["W_mean"]))
    cands.sort(key=lambda x: (x[0], x[3]))
    return cands[0]

def tune_cascade_for_target(target=0.85):
    """Tune cascade reliability first, then work.

    The previous v6 objective included a work penalty large enough to select a
    lower-reliability cascade. For a matched-reliability comparison, reliability
    must be matched before comparing energetic load.
    """
    cands = []
    for lw in np.linspace(3.0, 9.0, 13):
        for ll in np.linspace(1.0, 6.2, 18):
            r = run_cascade_ensemble(a_low=0.8, a_high=3.0, b=1.0, lam_write=float(lw),
                                     lam_latch=float(ll), tau_write=2.0, tau_cons=20.0,
                                     n_ens=650, dt=DT,
                                     seed=seed_from(("tunecasc", lw, ll), 0))
            cands.append((abs(r["p_success"] - target), float(lw), float(ll),
                          r["p_success"], r["W_mean"]))
    near = [c for c in cands if c[0] <= 0.015]
    if near:
        near.sort(key=lambda x: (x[0], x[4]))
        return near[0]
    cands.sort(key=lambda x: (x[0], x[4]))
    return cands[0]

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
# EXPERIMENT 1B  overwrite reliability-cost across intrinsic time scales
# -----------------------------
EXP1_TARGET = 0.90
EXP1_TAU_LAMS = {
    0.01: np.geomspace(1.0, 320.0, 16),
    0.03: np.geomspace(1.0, 140.0, 16),
    0.10: np.geomspace(1.0,  60.0, 16),
    0.30: np.geomspace(1.0,  30.0, 16),
    1.00: np.geomspace(1.0,  16.0, 16),
    2.00: np.geomspace(1.0,  12.0, 16),
    5.00: np.geomspace(1.0,  12.0, 16),
    10.0: np.geomspace(1.0,  20.0, 16),
}
if FAST_MODE or SMOKE_MODE:
    EXP1_TAU_LAMS = {
        tau: np.geomspace(float(vals[0]), float(vals[-1]), 9)
        for tau, vals in EXP1_TAU_LAMS.items()
    }


def _interp_cost_at_target(rows, target):
    """Monotone interpolation on a tuning sweep; used only to seed calibration."""
    rows = sorted(rows, key=lambda r: float(r["lam_max"]))
    p = np.array([float(r["p_success"]) for r in rows])
    q = np.array([float(r["Q_mean"]) for r in rows])
    w = np.array([float(r["W_mean"]) for r in rows])
    lam = np.array([float(r["lam_max"]) for r in rows])
    pmono = np.maximum.accumulate(p)
    pu, idx = np.unique(pmono, return_index=True)
    if len(pu) < 2 or target < pu[0] or target > pu[-1]:
        return np.nan, np.nan, np.nan
    return (float(np.interp(target, pu, q[idx])),
            float(np.interp(target, pu, w[idx])),
            float(np.interp(target, pu, lam[idx])))


def _calibrate_exp1_lambda(sub, tau, dt_eff, lam_star, target):
    """Bracketed tuning-only calibration; final evaluation remains independent."""
    if not np.isfinite(lam_star):
        return np.nan, []

    rr = sorted(sub, key=lambda r: float(r["lam_max"]))
    x = np.array([float(r["lam_max"]) for r in rr])
    yraw = np.array([float(r["p_success"]) for r in rr])
    y = np.maximum.accumulate(yraw)
    if target < y[0] or target > y[-1]:
        return np.nan, []

    # Initial monotone bracket from the sweep.
    ilo_candidates = np.where(y <= target)[0]
    ihi_candidates = np.where(y >= target)[0]
    ilo = int(ilo_candidates[-1]) if len(ilo_candidates) else 0
    ihi = int(ihi_candidates[0]) if len(ihi_candidates) else len(x) - 1
    if ilo == ihi:
        ilo = max(0, ilo - 1)
        ihi = min(len(x) - 1, ihi + 1)
    lo_lam, lo_p = float(x[ilo]), float(y[ilo])
    hi_lam, hi_p = float(x[ihi]), float(y[ihi])
    if lo_lam > hi_lam:
        lo_lam, hi_lam = hi_lam, lo_lam
        lo_p, hi_p = hi_p, lo_p

    tune_n = 700 if SMOKE_MODE else (1200 if FAST_MODE else 2400)
    tune_reps = 1 if SMOKE_MODE else (2 if FAST_MODE else 3)
    calibrations = []

    for attempt in range(3):
        lam_star = float(np.clip(lam_star, lo_lam, hi_lam))
        cal = batched_write(reps=tune_reps,
                            tag=f"exp1b_cal{attempt+1}_tau{tau:g}_{lam_star:.8g}",
                            a=1.5, b=1.0, lam_max=lam_star, tau=float(tau),
                            n_ens=tune_n, dt=dt_eff, start="mix")
        cal["phase"] = f"calibration_{attempt+1}"
        cal["dt_used"] = dt_eff
        cal["target"] = target
        cal["n_ens"] = tune_n
        cal["reps"] = tune_reps
        calibrations.append(cal)
        pcal = float(cal["p_success"])
        if abs(pcal - target) <= 0.003:
            break

        if pcal < target:
            lo_lam, lo_p = lam_star, pcal
        else:
            hi_lam, hi_p = lam_star, pcal

        # Secant interpolation inside the maintained bracket; bisection fallback.
        if hi_p > lo_p + 1e-5 and hi_lam > lo_lam:
            frac = np.clip((target - lo_p) / (hi_p - lo_p), 0.05, 0.95)
            lam_star = lo_lam + frac * (hi_lam - lo_lam)
        else:
            lam_star = 0.5 * (lo_lam + hi_lam)

    return float(lam_star), calibrations


def exp1b_overwrite():
    log("== Experiment 1B: overwrite reliability-cost across intrinsic time scales ==")
    ts = intrinsic_timescales(a=1.5, b=1.0)
    rows = []
    summary = []
    tuning_rows = []
    for tau, lam_grid in EXP1_TAU_LAMS.items():
        dt_eff = adaptive_dt(tau, DT, min_steps=400)
        sub = []
        for lam in lam_grid:
            r = batched_write(reps=REPS, tag=f"exp1b_tau{tau:g}_dt{dt_eff:.3e}",
                              a=1.5, b=1.0, lam_max=float(lam), tau=float(tau),
                              n_ens=N_ENS, dt=dt_eff, start="mix")
            r["dt_used"] = dt_eff
            r["tau_over_twell"] = float(tau / ts["tau_well"])
            r["tau_over_tkramers"] = float(tau / ts["tau_kramers"])
            # For a triangular pulse, max |d lambda/dt| = 2 lambda_max/tau.
            # rho is that ramp rate nondimensionalized by the local relaxation time.
            r["drive_rate_rho"] = float(2.0 * float(lam) * ts["tau_well"] / float(tau))
            rows.append(r)
            sub.append(r)
        q_interp, w_interp, lam90 = _interp_cost_at_target(sub, EXP1_TARGET)
        lam_final, calibrations = _calibrate_exp1_lambda(sub, tau, dt_eff, lam90, EXP1_TARGET)
        tuning_rows.extend(calibrations)
        if np.isfinite(lam_final):
            final = batched_write(reps=REPS,
                                  tag=f"exp1b_independent_final_tau{tau:g}_{lam_final:.8g}",
                                  a=1.5, b=1.0, lam_max=lam_final, tau=float(tau),
                                  n_ens=N_ENS, dt=dt_eff, start="mix")
            p_eval = final["p_success"]
            q90 = final["Q_mean"]
            w90 = final["W_mean"]
            q90_sd = final["Q_mean_sd"]
            w90_sd = final["W_mean_sd"]
        else:
            p_eval = q90 = w90 = q90_sd = w90_sd = np.nan
        summary.append({
            "tau": float(tau),
            "dt_used": dt_eff,
            "tau_over_twell": float(tau / ts["tau_well"]),
            "tau_over_tkramers": float(tau / ts["tau_kramers"]),
            "drive_rate_rho_at_target": (float(2.0 * lam_final * ts["tau_well"] / float(tau))
                                          if np.isfinite(lam_final) else np.nan),
            "target": EXP1_TARGET,
            "p_target_eval": p_eval,
            "target_error": p_eval - EXP1_TARGET if np.isfinite(p_eval) else np.nan,
            "Q_at_target": q90,
            "Q_at_target_sd": q90_sd,
            "W_at_target": w90,
            "W_at_target_sd": w90_sd,
            "lambda_at_target": lam_final,
            "lambda_interp_seed": lam90,
            "Q_interp_seed": q_interp,
            "W_interp_seed": w_interp,
            "p_max": float(max(r["p_success"] for r in sub)),
        })
        if np.isfinite(p_eval) and abs(p_eval - EXP1_TARGET) > 0.015:
            log(f"  WARNING exp1 tau={tau:g}: independent p={p_eval:.3f} "
                f"outside 0.90 +/- 0.015")
        log(f"  tau={tau:g}, dt={dt_eff:.2e}, tau/twell={tau/ts['tau_well']:.2f}, "
            f"pmax={summary[-1]['p_max']:.3f}, p_eval={p_eval:.3f}, "
            f"Q@90~={q90:.3g}, W@90~={w90:.3g}")
    dump_csv("exp1b_overwrite_reliability_cost.csv", rows,
             ["tau", "dt_used", "tau_over_twell", "tau_over_tkramers", "drive_rate_rho",
              "lam_max", "barrier", "p_success", "p_success_sd",
              "W_mean", "W_mean_sd", "Q_mean", "Q_mean_sd",
              "dU_mean", "dU_mean_sd"])
    dump_csv("exp1b_target_summary.csv", summary,
             ["tau", "dt_used", "tau_over_twell", "tau_over_tkramers", "drive_rate_rho_at_target",
              "target", "p_target_eval", "target_error",
              "Q_at_target", "Q_at_target_sd", "W_at_target", "W_at_target_sd",
              "lambda_at_target", "lambda_interp_seed", "Q_interp_seed",
              "W_interp_seed", "p_max"])
    dump_csv("tuning_exp1b_target.csv", tuning_rows,
             ["phase", "tau", "dt_used", "target", "lam_max",
              "p_success", "p_success_sd", "Q_mean", "Q_mean_sd",
              "W_mean", "W_mean_sd", "n_ens", "reps"])


# -----------------------------
# EXPERIMENT 2  writing speed
# -----------------------------
def exp2_speed():
    log("== Experiment 2: writing speed from sub-relaxation to slow release ==")
    taus = np.geomspace(0.02, 60.0, 18)
    rows = []
    ts = intrinsic_timescales(a=1.5, b=1.0)
    for tau in taus:
        dt_eff = adaptive_dt(tau, DT, min_steps=400)
        r = batched_write(reps=REPS, tag=f"exp2_dt{dt_eff:.3e}", a=1.5, b=1.0,
                          lam_max=3.0, tau=float(tau), n_ens=N_ENS,
                          dt=dt_eff, start="left")
        r["dt_used"] = dt_eff
        r["tau_over_twell"] = float(tau / ts["tau_well"])
        r["tau_over_tkramers"] = float(tau / ts["tau_kramers"])
        rows.append(r)
    dump_csv("exp2_speed_reliability.csv", rows,
             ["tau", "dt_used", "tau_over_twell", "tau_over_tkramers",
              "barrier", "p_success", "p_success_sd",
              "W_mean", "W_mean_sd", "Q_mean", "Q_mean_sd",
              "dU_mean", "dU_mean_sd"])

# -----------------------------
# EXPERIMENT 3  barrier / lifetime  --  MATCHED RELIABILITY (fix #2)
# -----------------------------
def exp3_barrier():
    log("== Experiment 3: barrier vs lifetime/write cost (matched reliability p=0.90) ==")
    a_grid = np.linspace(0.5, 4.0, 12)
    lam_grid = np.linspace(1.0, 16.0, 20)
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
# EXPERIMENT 4  cascade (matched reliability, reports Q -- fix #3)
# -----------------------------
def exp4_cascade():
    log("== Experiment 4: matched-reliability cascade (reports heat Q) ==")
    target = 0.85
    _, lam_direct, p_d, W_d = tune_direct_for_target(target)
    _, lam_write, lam_latch, p_c, W_c = tune_cascade_for_target(target)
    log(f"Direct tuned:  lam={lam_direct:.3f}, p~{p_d:.3f}")
    log(f"Cascade tuned: lam_write={lam_write:.3f}, lam_latch={lam_latch:.3f}, p~{p_c:.3f}")

    direct_candidates = []
    tuning_rows = []
    for lm in np.linspace(max(0.5, lam_direct - 0.25), lam_direct + 0.10, 8):
        r = batched_write(reps=REPS, tag=f"exp4_direct_refine_{lm:.3f}", a=3.0, b=1.0,
                          lam_max=float(lm), tau=6.0, n_ens=N_ENS, dt=DT, start="left")
        direct_candidates.append((abs(r["p_success"] - target), float(lm), r))
        tuning_rows.append({"arch": "direct", "phase": "refine", "lam_write": float(lm),
                            "lam_latch": 0.0, "p_success": r["p_success"],
                            "p_success_sd": r["p_success_sd"], "W_mean": r["W_mean"],
                            "Q_mean": r["Q_mean"]})
    direct_candidates.sort(key=lambda x: (x[0], x[2]["W_mean"]))
    _, lam_direct, direct = direct_candidates[0]

    cascade_candidates = []
    for ll in np.linspace(max(0.5, lam_latch - 0.60), lam_latch + 0.80, 8):
        r = batched_cascade(reps=REPS, tag=f"exp4_casc_refine_{lam_write:.3f}_{ll:.3f}",
                            a_low=0.8, a_high=3.0, b=1.0,
                            lam_write=lam_write, lam_latch=float(ll),
                            tau_write=2.0, tau_cons=20.0, n_ens=N_ENS, dt=DT)
        cascade_candidates.append((abs(r["p_success"] - target), float(ll), r))
        tuning_rows.append({"arch": "cascade", "phase": "refine", "lam_write": float(lam_write),
                            "lam_latch": float(ll), "p_success": r["p_success"],
                            "p_success_sd": r["p_success_sd"], "W_mean": r["W_mean"],
                            "Q_mean": r["Q_mean"]})
    cascade_candidates.sort(key=lambda x: (x[0], x[2]["W_mean"]))
    _, lam_latch, cascade_tuned = cascade_candidates[0]
    log(f"Direct tuned:  lam={lam_direct:.3f}, p={direct['p_success']:.3f}")
    log(f"Cascade tuned: lam_write={lam_write:.3f}, lam_latch={lam_latch:.3f}, "
        f"p={cascade_tuned['p_success']:.3f}")

    # Report only independent evaluation streams, never the selected tuning rows.
    direct = batched_write(reps=REPS, tag="exp4_direct_independent_final",
                           a=3.0, b=1.0, lam_max=float(lam_direct), tau=6.0,
                           n_ens=N_ENS, dt=DT, start="left")
    cascade = batched_cascade(reps=REPS, tag="exp4_cascade_independent_final",
                              a_low=0.8, a_high=3.0, b=1.0,
                              lam_write=float(lam_write), lam_latch=float(lam_latch),
                              tau_write=2.0, tau_cons=20.0, n_ens=N_ENS, dt=DT)
    log(f"Direct independent:  p={direct['p_success']:.3f}")
    log(f"Cascade independent: p={cascade['p_success']:.3f}")
    if abs(direct["p_success"] - cascade["p_success"]) > 0.01:
        log("  WARNING: cascade architectures differ by more than 0.01 in final reliability")

    rows = [
        {"arch": "direct", "barrier": 3.0,
         "p_success": direct["p_success"], "p_success_sd": direct["p_success_sd"],
         "W_mean": direct["W_mean"], "W_mean_sd": direct["W_mean_sd"],
         "Q_mean": direct["Q_mean"], "Q_mean_sd": direct["Q_mean_sd"],
         "dU_mean": direct["dU_mean"], "dU_mean_sd": direct["dU_mean_sd"],
         "W_stage1_mean": direct["W_mean"], "W_stage2_mean": 0.0,
         "lam_write": lam_direct, "lam_latch": 0.0},
        {"arch": "cascade", "barrier": 3.0,
         "p_success": cascade["p_success"], "p_success_sd": cascade["p_success_sd"],
         "W_mean": cascade["W_mean"], "W_mean_sd": cascade["W_mean_sd"],
         "Q_mean": cascade["Q_mean"], "Q_mean_sd": cascade["Q_mean_sd"],
         "dU_mean": cascade["dU_mean"], "dU_mean_sd": cascade["dU_mean_sd"],
         "W_stage1_mean": cascade["W_stage1_mean"], "W_stage2_mean": cascade["W_stage2_mean"],
         "lam_write": lam_write, "lam_latch": lam_latch},
    ]
    dump_csv("exp4_cascade_matched.csv", rows,
             ["arch", "barrier", "p_success", "p_success_sd", "W_mean", "W_mean_sd",
              "Q_mean", "Q_mean_sd", "dU_mean", "dU_mean_sd",
              "W_stage1_mean", "W_stage2_mean", "lam_write", "lam_latch"])
    dump_csv("tuning_exp4_cascade.csv", tuning_rows,
             ["arch", "phase", "lam_write", "lam_latch", "p_success",
              "p_success_sd", "W_mean", "Q_mean"])

# -----------------------------
# VALIDATION  quasi-static trend
# -----------------------------
def validation_quasistatic():
    log("== Validation: slow-protocol heat trend ==")
    taus = np.geomspace(1.0, 120.0, 10)
    rows = []
    for tau in taus:
        rows.append(batched_write(reps=REPS, tag="valid", a=1.5, b=1.0, lam_max=3.0,
                                  tau=float(tau), n_ens=max(1000, int(N_ENS * 0.75)),
                                  dt=DT, start="left"))
    tau_arr = np.array([r["tau"] for r in rows])
    Q_arr = np.array([r["Q_mean"] for r in rows])
    valid = (Q_arr > 0) & np.isfinite(Q_arr)
    tail = np.where(valid)[0][-5:]
    slope = np.polyfit(np.log(tau_arr[tail]), np.log(Q_arr[tail]), 1)[0] if len(tail) >= 3 else np.nan
    for r in rows:
        r["loglog_tail_slope"] = slope
    log(f"Quasi-static validation tail slope ~ {slope:.3f}")
    dump_csv("validation_quasistatic.csv", rows,
             ["tau", "barrier", "p_success", "p_success_sd", "W_mean", "W_mean_sd",
              "Q_mean", "Q_mean_sd", "dU_mean", "dU_mean_sd", "loglog_tail_slope"])

# -----------------------------
# dt CONVERGENCE CHECK (standard + fast regime)
# -----------------------------
def dt_convergence_check():
    log("== dt convergence check: standard and fast-write regimes ==")
    rows = []
    cases = [
        ("standard", 6.0, 3.0, [DT, DT / 2.0, DT / 4.0]),
        ("fast", 0.10, 30.0, [0.10 / 200.0, 0.10 / 400.0, 0.10 / 800.0]),
    ]
    ncheck = 600 if SMOKE_MODE else (1800 if FAST_MODE else 3000)
    for case, tau, lam, dts in cases:
        for dt_ in dts:
            qs, ws, ps = [], [], []
            for r in range(4):
                out = run_write_ensemble(a=1.5, b=1.0, lam_max=lam, tau=tau,
                                         n_ens=ncheck, dt=dt_,
                                         seed=seed_from(("dtcheck", case, dt_, r), 0),
                                         start="mix" if case == "fast" else "left")
                qs.append(out["Q_mean"]); ws.append(out["W_mean"]); ps.append(out["p_success"])
            row = {
                "case": case, "tau": tau, "lam_max": lam, "dt": dt_,
                "Q_mean": float(np.mean(qs)), "Q_sd": float(np.std(qs, ddof=1)),
                "W_mean": float(np.mean(ws)), "W_sd": float(np.std(ws, ddof=1)),
                "p_success": float(np.mean(ps)), "p_sd": float(np.std(ps, ddof=1)),
            }
            rows.append(row)
            log(f"  {case:8s} tau={tau:g}, dt={dt_:.2e}: "
                f"p={row['p_success']:.4f}, Q={row['Q_mean']:.4f} +/- {row['Q_sd']:.4f}")
    dump_csv("dt_convergence.csv", rows,
             ["case", "tau", "lam_max", "dt", "p_success", "p_sd",
              "W_mean", "W_sd", "Q_mean", "Q_sd"])

# -----------------------------
# SCALING ANALYSIS  (explicit scenario, not a universal bound)
# -----------------------------
def feasibility_analysis():
    log("== Physical scaling scenario ==")
    kB = 1.380649e-23
    T = 310.0
    kT = kB * T
    LANDAUER = kT * np.log(2.0)
    GLB90 = kT * (np.log(2.0) + 0.90 * np.log(0.90) + 0.10 * np.log(0.10))

    NA = 6.02214076e23
    E_ATP = 50.0e3 / NA
    ATP_in_kT = E_ATP / kT

    # Updated rat cortical signaling budget from Howarth et al. (2012):
    # 20.4 umol ATP g^-1 min^-1.  Convert this rate directly to a per-neuron
    # rate using the 9.2e7 neurons/g density used by Attwell & Laughlin (2001).
    # This avoids treating an already rate-integrated budget as ATP/spike and
    # multiplying it by firing rate a second time.
    SIGNAL_UMOL_ATP_G_MIN = 20.4
    NEURON_DENSITY_PER_G = 9.2e7
    ATP_SIGNAL_RATE_PER_NEURON_S = (
        SIGNAL_UMOL_ATP_G_MIN * 1e-6 * NA / 60.0 / NEURON_DENSITY_PER_G
    )
    ATP_AP_OLD_MODEL = 3.84e8

    N_PROT_COPIES = 1.5e3
    PROT_LEN = 300
    ATP_PER_BOND = 4
    ATP_rewrite_synapse = N_PROT_COPIES * PROT_LEN * ATP_PER_BOND
    SYN_PER_NEURON = 1.0e4
    FRAC_POTENTIATED = 0.10
    ATP_rewrite_neuron = ATP_rewrite_synapse * SYN_PER_NEURON * FRAC_POTENTIATED
    WINDOW_S = 3600.0
    ATP_signal_hour = ATP_SIGNAL_RATE_PER_NEURON_S * WINDOW_S
    ATP_rewrite_hour = ATP_rewrite_neuron

    def J(atp):
        return atp * E_ATP

    # Representative electronic-memory write energies from Marinella (2013),
    # Table 2: DRAM ~0.005 pJ/bit, ReRAM <1 pJ, STT-MRAM ~4 pJ,
    # PC-RAM ~6 pJ; the upper bracket keeps the SCM target <10 pJ/switch.
    E_ELECTRONIC_LOW = 5.0e-15
    E_ELECTRONIC_HIGH = 1.0e-11

    # Compare like with like: use the p=0.90 mixed-start overwrite summary
    # at tau=2 t0. This preserves the V10 feasibility anchor while Fig. 1 now
    # spans protocols from far below the intrawell time to the slow regime.
    SIM_OVERWRITE_TARGET = EXP1_TARGET
    SIM_OVERWRITE_TAU = 2.0
    target_rows = load_csv("exp1b_target_summary.csv")
    chosen = min(target_rows, key=lambda r: abs(float(r["tau"]) - SIM_OVERWRITE_TAU))
    if (not np.isfinite(float(chosen["Q_at_target"]))
            or abs(float(chosen["target_error"])) > 0.02):
        raise RuntimeError("Independent Fig. 1 evaluation did not match p=0.90 "
                           "within +/-0.02 at tau=2.")
    Q_sim_kT = float(chosen["Q_at_target"])
    W_sim_kT = float(chosen["W_at_target"])
    Q_sim_J = Q_sim_kT * kT
    ratio_qsim_rewrite = Q_sim_J / J(ATP_rewrite_synapse)
    log(f"Simulated 90% overwrite heat = {Q_sim_kT:.2f} kT = {Q_sim_J:.2e} J")
    log(f"  simulated heat/rewrite(biosynth) = {ratio_qsim_rewrite:.2e}")

    ladder = [
        ("Landauer bound, 1 bit", LANDAUER, "ideal thermodynamic floor"),
        ("Generalized Landauer floor, p=0.90", GLB90, "ideal overwrite floor"),
        ("Simulated heat, 90% overwrite (model)", Q_sim_J, "matched finite-time model heat"),
        ("One ATP hydrolysis", E_ATP, "chemical quantum"),
        ("Electronic memory write, low", E_ELECTRONIC_LOW, "DRAM-scale bit write"),
        ("Electronic memory write, high", E_ELECTRONIC_HIGH, "SCM/flash-scale upper bracket"),
        ("Persistent rewrite, per synapse", J(ATP_rewrite_synapse), "biosynthetic durable change"),
        ("Action potential, older Na+ model", J(ATP_AP_OLD_MODEL), "historical transient AP term"),
        ("Cortical signaling, per neuron per second", J(ATP_SIGNAL_RATE_PER_NEURON_S),
         "updated rate-based signaling budget"),
        ("Integrated rewrite load, per neuron/hr", J(ATP_rewrite_hour), "writing over window"),
        ("Integrated signaling, per neuron/hr", J(ATP_signal_hour), "signaling over window"),
    ]
    rows = [{"quantity": n, "energy_J": e, "energy_kT": e / kT, "energy_ATP": e / E_ATP, "note": nt}
            for (n, e, nt) in ladder]
    with open(os.path.join(DATA, "feasibility_ladder.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["quantity", "energy_J", "energy_kT", "energy_ATP", "note"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    r_rewrite_vs_signal = ATP_rewrite_hour / ATP_signal_hour
    r_landauer_vs_rewrite = LANDAUER / J(ATP_rewrite_synapse)
    ratios = {
        "ATP_in_kT": ATP_in_kT,
        "GLB90_J": GLB90,
        "sim_overwrite_target_p": SIM_OVERWRITE_TARGET,
        "sim_overwrite_tau_t0": SIM_OVERWRITE_TAU,
        "sim_heat_per_write_kT": Q_sim_kT,
        "sim_work_per_write_kT": W_sim_kT,
        "sim_heat_per_write_J": Q_sim_J,
        "sim_heat_fraction_of_rewrite": ratio_qsim_rewrite,
        "electronic_memory_write_low_J": E_ELECTRONIC_LOW,
        "electronic_memory_write_high_J": E_ELECTRONIC_HIGH,
        "signaling_umol_ATP_g_min": SIGNAL_UMOL_ATP_G_MIN,
        "neuron_density_per_g": NEURON_DENSITY_PER_G,
        "signaling_ATP_per_neuron_s": ATP_SIGNAL_RATE_PER_NEURON_S,
        "rewrite_per_synapse_J": J(ATP_rewrite_synapse),
        "rewrite_per_neuron_hour_J": J(ATP_rewrite_hour),
        "signaling_per_neuron_hour_J": J(ATP_signal_hour),
        "rewrite_fraction_of_signaling": r_rewrite_vs_signal,
        "rewrite_fraction_percent": r_rewrite_vs_signal * 100,
        "landauer_fraction_of_biosynthetic_rewrite": r_landauer_vs_rewrite,
    }
    with open(os.path.join(DATA, "feasibility_ratios.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value"])
        for k, v in ratios.items():
            w.writerow([k, v])
    log(f"Cortical signaling rate = {ATP_SIGNAL_RATE_PER_NEURON_S:.3e} ATP/neuron/s")
    log(f"Rewrite/signaling scenario = {r_rewrite_vs_signal:.2e} "
        f"({r_rewrite_vs_signal*100:.4f}%)")

# -----------------------------
# SENSITIVITY ANALYSIS
# -----------------------------
def sensitivity_analysis():
    log("== Sensitivity analysis ==")
    NA = 6.02214076e23
    ATP_signal_rate = 20.4e-6 * NA / 60.0 / 9.2e7
    ATP_signal_hour = ATP_signal_rate * 3600.0
    SYN_PER_NEURON = 1.0e4
    PROT_LEN = 300
    ATP_PER_BOND = 4
    copies_list = [500, 1500, 5000]
    frac_list = [0.01, 0.05, 0.10, 0.20]

    def ratio(copies, frac):
        return (copies * PROT_LEN * ATP_PER_BOND * SYN_PER_NEURON * frac) / ATP_signal_hour

    rows = []
    for c in copies_list:
        row = {"protein_copies_per_synapse": c}
        for f in frac_list:
            row[f"frac_{int(f*100)}pct"] = ratio(c, f) * 100.0
        rows.append(row)
    fields = ["protein_copies_per_synapse"] + [f"frac_{int(f*100)}pct" for f in frac_list]
    with open(os.path.join(DATA, "sensitivity_ratio.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    context_rows = []
    central_rewrite_atp = 1500 * PROT_LEN * ATP_PER_BOND * SYN_PER_NEURON * 0.10
    for signal_factor in [0.5, 1.0, 2.0]:
        for window_h in [0.5, 1.0, 4.0]:
            denom = ATP_signal_rate * signal_factor * window_h * 3600.0
            context_rows.append({
                "signaling_rate_factor": signal_factor,
                "measurement_window_h": window_h,
                "rewrite_fraction_percent": 100.0 * central_rewrite_atp / denom,
            })
    dump_csv("sensitivity_context.csv", context_rows,
             ["signaling_rate_factor", "measurement_window_h",
              "rewrite_fraction_percent"])
    log("Sensitivity CSV written.")

# =============================================================
# ISO-SUCCESS PROTOCOL-SHAPE COMPARISON (van Rossum) -- Fig. 6
# All shapes share the same release and unbiased readout window.
# =============================================================
ISO_A = 1.0
ISO_B = 5.0 ** 0.25
ISO_TARGET = 0.90
ISO_RELEASE = 1.0
ISO_READ = 1.0
ISO_SHAPES = ["linear", "jump_crawl", "s_curve"]
if FAST_MODE:
    ISO_TAUS = np.geomspace(3.0, 24.0, 5)
    ISO_LAMS = np.linspace(1.2, 10.0, 12)
    ISO_TUNE_NENS = 700
    ISO_TUNE_REPS = 2
    ISO_EVAL_NENS = 1200
    ISO_EVAL_REPS = 4
else:
    ISO_TAUS = np.geomspace(3.0, 30.0, 9)
    ISO_LAMS = np.linspace(1.2, 10.0, 18)
    ISO_TUNE_NENS = 1100
    ISO_TUNE_REPS = 2
    ISO_EVAL_NENS = N_ENS
    ISO_EVAL_REPS = REPS


def shape_lambda(shape, lam_max, n_steps):
    """Drive segment from 0 to lam_max; release/readout are added separately."""
    tn = np.linspace(0.0, 1.0, n_steps + 1)
    if shape == "linear":
        lam = lam_max * tn
    elif shape == "jump_crawl":
        jf = 0.25
        lam = np.linspace(lam_max * jf, lam_max * (1.0 - jf), n_steps + 1)
        lam[0] = 0.0
        lam[-1] = lam_max
    elif shape == "s_curve":
        lam = np.where(tn <= 0.5, 2.0 * lam_max * tn ** 2,
                       lam_max * (1.0 - 2.0 * (1.0 - tn) ** 2))
    else:
        raise ValueError(shape)
    return lam


def complete_shape_protocol(shape, lam_max, tau_drive, dt):
    n_drive = max(4, int(round(tau_drive / dt)))
    n_release = max(2, int(round(ISO_RELEASE / dt)))
    n_read = max(2, int(round(ISO_READ / dt)))
    drive = shape_lambda(shape, lam_max, n_drive)
    release = np.linspace(lam_max, 0.0, n_release + 1)[1:]
    read = np.zeros(n_read)
    return np.concatenate([drive, release, read])


def run_protocol_ensemble(lam, a, b, n_ens, dt, seed,
                          kT=1.0, mu=1.0, start="left"):
    rng = np.random.default_rng(seed)
    n_steps = len(lam) - 1
    dlam = np.diff(lam)
    w = initialize_w(rng, n_ens, a, b, kT=kT, start=start)
    U_initial = U(w, a, b, lam[0])
    W = np.zeros(n_ens)
    sqrt2 = np.sqrt(2.0 * mu * kT * dt)
    for k in range(n_steps):
        force = -Uprime(w, a, b, lam[k])
        w_next = w + mu * force * dt + sqrt2 * rng.standard_normal(n_ens)
        W += -0.5 * (w + w_next) * dlam[k]
        w = w_next
    dU = U(w, a, b, lam[-1]) - U_initial
    Q = W - dU
    succ = w > 0.0
    return {"p_success": float(succ.mean()), "W_mean": float(W.mean()),
            "Q_mean": float(Q.mean()), "dU_mean": float(dU.mean()),
            "Q_succ": float(Q[succ].mean()) if succ.any() else np.nan}


def batched_shape_protocol(shape, tau, lam_max, reps, n_ens, tag):
    vals = []
    lam = complete_shape_protocol(shape, lam_max, tau, DT)
    for rep in range(reps):
        vals.append(run_protocol_ensemble(
            lam, ISO_A, ISO_B, n_ens, DT,
            seed=seed_from(("iso", tag, shape, tau, lam_max), rep)))
    out = {"shape": shape, "tau": float(tau), "lam_max": float(lam_max),
           "total_duration": float(tau + ISO_RELEASE + ISO_READ)}
    for key in ["p_success", "W_mean", "Q_mean", "dU_mean", "Q_succ"]:
        arr = np.array([v[key] for v in vals], dtype=float)
        out[key] = float(np.nanmean(arr))
        out[key + "_sd"] = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0
    return out


def exp6_protocol_shapes():
    log("== Experiment 6: post-release iso-success protocol-shape comparison ==")
    rows = []
    tuning_rows = []
    for shape in ISO_SHAPES:
        for tau in ISO_TAUS:
            coarse = []
            for lm in ISO_LAMS:
                r = batched_shape_protocol(shape, float(tau), float(lm),
                                           ISO_TUNE_REPS, ISO_TUNE_NENS,
                                           tag=f"coarse_{shape}_{tau:.6f}_{lm:.6f}")
                rec = {**r, "phase": "coarse", "target": ISO_TARGET,
                       "reps": ISO_TUNE_REPS, "n_ens": ISO_TUNE_NENS}
                tuning_rows.append(rec)
                coarse.append({"lam_max": r["lam_max"], "p_success": r["p_success"]})
            lam_star = _monotone_target_lambda(coarse, ISO_TARGET)
            if not np.isfinite(lam_star):
                log(f"  {shape:11s} tau={tau:6.2f}: target not bracketed")
                continue

            # Calibration remains separate from the final evaluation.
            for attempt in range(2):
                cal = batched_shape_protocol(shape, float(tau), lam_star,
                                             3 if not FAST_MODE else 2,
                                             1600 if not FAST_MODE else 900,
                                             tag=f"cal_{attempt}_{shape}_{tau:.6f}")
                tuning_rows.append({**cal, "phase": f"calibration_{attempt+1}",
                                    "target": ISO_TARGET,
                                    "reps": 3 if not FAST_MODE else 2,
                                    "n_ens": 1600 if not FAST_MODE else 900})
                if abs(cal["p_success"] - ISO_TARGET) <= 0.003:
                    break
                near = sorted(coarse, key=lambda r: abs(r["lam_max"] - lam_star))[:5]
                x = np.array([r["lam_max"] for r in near])
                y = np.array([r["p_success"] for r in near])
                slope = np.polyfit(x, y, 1)[0] if len(np.unique(x)) >= 2 else np.nan
                if not np.isfinite(slope) or slope <= 0.005:
                    break
                delta = np.clip((ISO_TARGET - cal["p_success"]) / slope, -0.6, 0.6)
                lam_star = float(np.clip(lam_star + delta, ISO_LAMS[0], ISO_LAMS[-1]))

            # Reserve an independent evaluation after calibration.  If it
            # misses the declared tolerance, archive it as an additional
            # validation point, adjust lambda, and reserve a fresh stream for
            # the next evaluation.  Thus the row reported as final is never
            # itself used to select its own lambda.
            final = None
            for eval_attempt in range(3):
                final = batched_shape_protocol(
                    shape, float(tau), lam_star, ISO_EVAL_REPS, ISO_EVAL_NENS,
                    tag=(f"independent_final_{eval_attempt+1}_"
                         f"{shape}_{tau:.6f}"))
                error = final["p_success"] - ISO_TARGET
                if abs(error) <= 0.0095 or eval_attempt == 2:
                    break
                tuning_rows.append({
                    **final, "phase": f"validation_retry_{eval_attempt+1}",
                    "target": ISO_TARGET, "reps": ISO_EVAL_REPS,
                    "n_ens": ISO_EVAL_NENS,
                })
                near = sorted(coarse,
                              key=lambda r: abs(r["lam_max"] - lam_star))[:5]
                x = np.array([r["lam_max"] for r in near])
                y = np.array([r["p_success"] for r in near])
                slope = (np.polyfit(x, y, 1)[0]
                         if len(np.unique(x)) >= 2 else np.nan)
                if not np.isfinite(slope) or slope <= 0.005:
                    slope = 0.02
                delta = np.clip(-error / slope, -0.4, 0.4)
                lam_star = float(np.clip(lam_star + delta,
                                         ISO_LAMS[0], ISO_LAMS[-1]))

            final["n_batches"] = ISO_EVAL_REPS
            final["lam_star"] = lam_star
            final["target_error"] = final["p_success"] - ISO_TARGET
            rows.append(final)
            status = "OK" if abs(final["target_error"]) <= 0.01 else "CHECK"
            log(f"  {shape:11s} tau={tau:6.2f} lam*={lam_star:5.3f} "
                f"p={final['p_success']:.3f} [{status}]")

    dump_csv("exp6_protocol_isosuccess.csv", rows,
             ["shape", "tau", "total_duration", "n_batches", "lam_star",
              "p_success", "p_success_sd", "target_error", "W_mean", "W_mean_sd",
              "Q_mean", "Q_mean_sd", "dU_mean", "dU_mean_sd", "Q_succ", "Q_succ_sd"])
    dump_csv("tuning_exp6_protocol_isosuccess.csv", tuning_rows,
             ["shape", "tau", "total_duration", "phase", "target", "lam_max",
              "p_success", "p_success_sd", "W_mean", "W_mean_sd", "Q_mean",
              "Q_mean_sd", "dU_mean", "dU_mean_sd", "Q_succ", "Q_succ_sd",
              "reps", "n_ens"])

    log("  -- post-release shape spread (independent final heat) --")
    for t in sorted(set(r["tau"] for r in rows)):
        sub = [r for r in rows if r["tau"] == t and abs(r["target_error"]) <= 0.01]
        if len(sub) < 2:
            continue
        qs = np.array([r["Q_mean"] for r in sub])
        log(f"     tau={t:6.2f}  dQ={qs.max()-qs.min():.3f} kT")


# -----------------------------
# ILLUSTRATIVE SETUP TRAJECTORY / DISTRIBUTIONS (V13 Fig. 1)
# -----------------------------
def setup_protocol_data(a=1.5, b=1.0, lam_max=4.0, tau=1.0,
                        n_ens=4000, dt=None, seed=314159):
    """Generate an illustrative ensemble for the model/protocol figure.

    The ensemble is briefly pre-equilibrated at lambda=0 before defining t=0.
    This removes the artificial early heat transient that can arise when the
    local-harmonic initialization is used only as an approximation to the exact
    stationary double-well distribution. Production experiments retain the
    harmonic-cloud initialization described in Methods.

    Cumulative heat is explicitly initialized at Q(0)=0 and all cumulative
    increments are plotted at their correct post-step times, eliminating a
    plotting-origin jump.
    """
    ts = intrinsic_timescales(a=a, b=b)
    if dt is None:
        dt = adaptive_dt(tau, DT, min_steps=1200)
    rng = np.random.default_rng(seed)
    w = initialize_w(rng, n_ens, a, b, start="mix")

    # Short unbiased equilibration used only for the illustrative figure.
    pre_dt = min(dt, ts["tau_well"] / 120.0)
    n_pre = max(20, int(round(5.0 * ts["tau_well"] / pre_dt)))
    sqrt_pre = np.sqrt(2.0 * pre_dt)
    for _ in range(n_pre):
        w += (-Uprime(w, a, b, 0.0)) * pre_dt + sqrt_pre * rng.standard_normal(n_ens)

    n_steps = max(10, int(round(tau / dt)))
    if n_steps % 2 == 1:
        n_steps += 1
    t, lam = write_protocol(lam_max, tau, n_steps)
    dlam = np.diff(lam)
    dt = tau / n_steps
    sqrt2 = np.sqrt(2.0 * dt)

    w0 = w.copy()
    U0 = U(w, a, b, lam[0])
    Wcum = np.zeros(n_ens)
    Qmean = np.zeros(n_steps + 1)
    Wmean = np.zeros(n_steps + 1)
    snapshots = {0: w.copy()}
    snap_idx = {0, n_steps // 2, n_steps}

    for k in range(n_steps):
        force = -Uprime(w, a, b, lam[k])
        w_next = w + force * dt + sqrt2 * rng.standard_normal(n_ens)
        Wcum += -0.5 * (w + w_next) * dlam[k]
        w = w_next
        dU = U(w, a, b, lam[k + 1]) - U0
        Wmean[k + 1] = Wcum.mean()
        Qmean[k + 1] = (Wcum - dU).mean()
        if (k + 1) in snap_idx:
            snapshots[k + 1] = w.copy()

    # Exact origin by definition.
    Qmean[0] = 0.0
    Wmean[0] = 0.0
    return {
        "t": t, "lam": lam, "Qmean": Qmean, "Wmean": Wmean,
        "snapshots": snapshots, "n_steps": n_steps,
        "a": a, "b": b, "lam_max": lam_max, "tau": tau,
        "tau_well": ts["tau_well"], "tau_kramers": ts["tau_kramers"],
        "w0": w0,
    }

# -----------------------------
# FIGURES
# -----------------------------
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "figure.dpi": 140, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "font.family": "DejaVu Sans",
})
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#444444"]

def glb(p):
    p = np.clip(p, 1e-9, 1.0 - 1e-9)
    return np.log(2.0) + p * np.log(p) + (1.0 - p) * np.log(1.0 - p)

def savefig(fig, name):
    png = os.path.join(FIG, name + ".png")
    fig.tight_layout()
    fig.savefig(png)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    return png

def make_fig1_setup():
    """V13 Fig. 1: model landscape, ensemble snapshots, drive and cumulative heat."""
    d = setup_protocol_data(a=1.5, b=1.0, lam_max=4.0, tau=1.0,
                            n_ens=(1200 if SMOKE_MODE else 4000),
                            seed=seed_from(("setup_figure",), 0))
    a, b, lam_max = d["a"], d["b"], d["lam_max"]
    t, lam, qmean = d["t"], d["lam"], d["Qmean"]
    n_steps = d["n_steps"]

    fig = plt.figure(figsize=(11.3, 5.7))
    outer = fig.add_gridspec(1, 2, width_ratios=[0.9, 1.7], wspace=0.28)

    # Panel A: stationary and maximally tilted energy landscape.
    axA = fig.add_subplot(outer[0, 0])
    wgrid = np.linspace(-2.2, 2.2, 700)
    axA.plot(wgrid, U(wgrid, a, b, 0.0), lw=2.0, label=r"$\lambda=0$")
    axA.plot(wgrid, U(wgrid, a, b, lam_max), lw=2.0,
             label=fr"$\lambda={lam_max:g}$")
    axA.set_xlabel(r"memory coordinate $w$")
    axA.set_ylabel(r"potential $U(w;\lambda)$ ($k_BT$)")
    axA.set_title("Bistable memory landscape")
    axA.legend(frameon=True, fontsize=8, loc="upper center")
    axA.text(-0.15, 1.04, "A", transform=axA.transAxes,
             fontsize=14, fontweight="bold", va="top")

    # Panel B: three snapshots above, heat/drive below.
    right = outer[0, 1].subgridspec(2, 1, height_ratios=[0.68, 1.32], hspace=0.42)
    top = right[0].subgridspec(1, 3, wspace=0.32)
    snap_indices = [0, n_steps // 2, n_steps]
    snap_titles = [r"$t=0$", r"$t=\tau_{write}/2$", r"$t=\tau_{write}$"]
    for j, (idx, ttl) in enumerate(zip(snap_indices, snap_titles)):
        axh = fig.add_subplot(top[0, j])
        vals = d["snapshots"][idx]
        axh.hist(vals, bins=48, density=True, alpha=0.82)
        axh.axvline(0, color="0.6", lw=0.8, ls=":")
        axh.set_xlim(-2.5, 2.5)
        axh.set_yticks([])
        axh.set_title(ttl, fontsize=9)
        if j == 0:
            axh.set_ylabel("density")
        # Keep the snapshot row visually quiet; the coordinate is obvious from ticks.

    axB = fig.add_subplot(right[1, 0])
    axB.plot(t, qmean, lw=2.0, label=r"cumulative heat $\langle Q(t)\rangle$")
    axB.set_xlabel(r"time $t/t_0$")
    axB.set_ylabel(r"cumulative heat ($k_BT$)")
    axB.set_ylim(bottom=min(-0.05, np.nanmin(qmean) * 1.1))
    axB2 = axB.twinx(); axB2.grid(False)
    axB2.plot(t, lam, lw=1.5, ls=":", color="0.45", label=r"control $\lambda(t)$")
    axB2.set_ylabel(r"control $\lambda$")
    axB2.spines["right"].set_visible(True)
    axB2.set_ylim(bottom=0)
    axB.annotate(r"$Q(0)=0$ by definition", xy=(0, 0), xytext=(0.08, 0.16),
                 textcoords="axes fraction", fontsize=7.5,
                 arrowprops=dict(arrowstyle="->", lw=0.8, color="0.35"))
    h1, l1 = axB.get_legend_handles_labels()
    h2, l2 = axB2.get_legend_handles_labels()
    axB.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5,
               frameon=True, facecolor="white", framealpha=0.95)
    axB.set_title("Triangular control and cumulative ensemble heat", fontsize=10, pad=8)
    axB.text(-0.09, 1.67, "B", transform=axB.transAxes,
             fontsize=14, fontweight="bold", va="top")

    return savefig(fig, "fig1_setup_protocol")


def make_fig2_reliability_cost():
    """Publication-ready reliability-cost figure (Fig. 2 in V13).

    Panel A: reliability versus dissipated heat across write durations.
    The compact legend is deliberately placed in the otherwise open upper-left
    region of the axes, with an opaque white background so no data/guide line
    can visually cut through the legend.

    Panel B: independently evaluated Q and W near p_success=0.90 versus write
    duration, with the intrinsic intrawell and zero-bias Kramers time scales.
    """
    rows = load_csv("exp1b_overwrite_reliability_cost.csv")
    summary = sorted(load_csv("exp1b_target_summary.csv"), key=lambda r: float(r["tau"]))
    taus_all = sorted(set(float(r["tau"]) for r in rows))
    # MVR revision: show log-spaced representative durations in panel A.
    requested = [0.01, 0.1, 1.0, 10.0]
    taus = [t for t in requested if any(abs(t-x) < 1e-12 for x in taus_all)]
    ts = intrinsic_timescales(a=1.5, b=1.0)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.55))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.88, wspace=0.30)

    # ------------------------------------------------------------------
    # Panel A: complete reliability-cost curves
    # ------------------------------------------------------------------
    ax = axes[0]
    p_line = np.linspace(0.505, 0.999, 350)
    q_bound = glb(p_line)
    ax.plot(q_bound, p_line, color="0.15", lw=1.7, ls="--", zorder=2,
            label="GLB")

    curve_colors = plt.cm.viridis(np.linspace(0.06, 0.94, len(taus)))
    markers = ["o", "s", "^", "D", "v", "P", "X", "h"]

    for i, tau in enumerate(taus):
        rr = sorted([r for r in rows if float(r["tau"]) == tau],
                    key=lambda r: float(r["Q_mean"]))
        q = col(rr, "Q_mean")
        p = col(rr, "p_success")
        qsd = col(rr, "Q_mean_sd")
        psd = col(rr, "p_success_sd")
        good = np.isfinite(q) & np.isfinite(p) & (q > 0)

        ax.errorbar(
            q[good], p[good], xerr=qsd[good], yerr=psd[good],
            marker=markers[i % len(markers)], ms=3.8, lw=1.35,
            capsize=1.5, elinewidth=0.75, color=curve_colors[i],
            label=f"{tau:g}", zorder=3
        )

    ax.set_xscale("log")
    ax.set_xlim(2e-3, 4e2)
    ax.set_ylim(0.49, 1.01)
    ax.set_xlabel(r"mean dissipated heat $\langle Q\rangle$ ($k_BT$)")
    ax.set_ylabel(r"write reliability $p_{\mathrm{success}}$")
    ax.set_title("Reliability-cost curves separate in the fast limit", pad=9)

    # Upper-left placement requested for readability.  A solid white legend
    # box prevents the GLB/data curves from crossing the labels visually.
    leg = ax.legend(
        title=r"$\tau_{\mathrm{write}}/t_0$",
        fontsize=7.1, title_fontsize=7.5,
        ncol=2, loc="upper left", bbox_to_anchor=(0.018, 0.982),
        frameon=True, fancybox=False, framealpha=0.97,
        facecolor="white", edgecolor="0.78",
        borderpad=0.45, labelspacing=0.30,
        handlelength=1.7, handletextpad=0.45, columnspacing=0.85
    )
    leg.set_zorder(20)

    ax.text(-0.13, 1.055, "A", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")

    # ------------------------------------------------------------------
    # Panel B: matched-reliability energy versus duration
    # ------------------------------------------------------------------
    ax = axes[1]
    ss = [r for r in summary
          if np.isfinite(float(r["Q_at_target"]))
          and abs(float(r["target_error"])) <= 0.02]
    tau = np.array([float(r["tau"]) for r in ss])
    q90 = np.array([float(r["Q_at_target"]) for r in ss])
    q90_sd = np.array([float(r["Q_at_target_sd"]) for r in ss])
    w90 = np.array([float(r["W_at_target"]) for r in ss])
    w90_sd = np.array([float(r["W_at_target_sd"]) for r in ss])

    tauhat = tau / ts["tau_well"]
    ax.errorbar(tauhat, q90, yerr=q90_sd, marker="o", ms=4.5,
                lw=1.8, capsize=2.2, label=r"dissipated heat $Q$")
    ax.errorbar(tauhat, w90, yerr=w90_sd, marker="s", ms=4.2,
                lw=1.45, ls="--", capsize=2.0, label=r"injected work $W$")

    ax.set_xscale("log")
    ax.set_yscale("log")

    # van Rossum's suggested reparameterization: local relaxation time = 1.
    ax.axvline(1.0, color="0.45", ls=":", lw=1.25, zorder=1)
    k_over_well = ts["tau_kramers"] / ts["tau_well"]
    ax.axvline(k_over_well, color="0.45", ls="-.", lw=1.25, zorder=1)

    ymin, ymax = ax.get_ylim()
    ax.text(0.92, ymax / 1.20, r"$\tau_{\rm well}$", rotation=90,
            va="top", ha="right", fontsize=7.3, color="0.35")
    ax.text(k_over_well * 1.08, ymax / 1.20, r"$\tau_K^0$", rotation=90,
            va="top", ha="left", fontsize=7.3, color="0.35")

    ax.set_xlabel(r"normalized duration $\hat\tau=\tau_{\mathrm{write}}/\tau_{\mathrm{well}}$")
    ax.set_ylabel(r"energy near $p_{\mathrm{success}}\approx0.90$ ($k_BT$)")
    ax.set_title("Energetic penalty of fast writing at matched reliability", pad=9)
    ax.legend(fontsize=7.4, loc="upper right", frameon=True,
              facecolor="white", framealpha=0.95, edgecolor="0.82")

    ax.text(-0.13, 1.055, "B", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")

    return savefig(fig, "fig2_reliability_cost")


def make_fig3_speed():
    rows = sorted(load_csv("exp2_speed_reliability.csv"), key=lambda r: float(r["tau"]))
    tau = col(rows, "tau"); p = col(rows, "p_success"); ps = col(rows, "p_success_sd")
    Q = col(rows, "Q_mean"); Qs = col(rows, "Q_mean_sd")
    ts = intrinsic_timescales(a=1.5, b=1.0)
    tauhat = tau / ts["tau_well"]
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.errorbar(tauhat, p, yerr=ps, marker="o", ms=4, lw=1.8, color=C[0], capsize=2)
    ax.set_xscale("log"); ax.set_xlabel(r"normalized duration $\hat\tau=\tau_{write}/\tau_{well}$")
    ax.set_ylabel(r"$p_{success}$", color=C[0]); ax.tick_params(axis="y", labelcolor=C[0])
    ax2 = ax.twinx(); ax2.grid(False)
    ax2.errorbar(tauhat, Q, yerr=Qs, marker="s", ms=4, lw=1.8, color=C[1], capsize=2)
    ax2.set_ylabel(r"mean dissipated heat $\langle Q\rangle$ ($k_BT$)", color=C[1])
    ax2.tick_params(axis="y", labelcolor=C[1]); ax2.spines["right"].set_visible(True)
    ax.axvline(tauhat[int(np.nanargmax(p))], ls="--", color="gray", lw=1, label=r"$\hat\tau^\star$")
    ax.axvline(1.0, ls=":", color="gray", lw=1, label=r"$\tau_{\mathrm{well}}$")
    ax.axvline(ts["tau_kramers"] / ts["tau_well"], ls="-.", color="gray", lw=1, label=r"$\tau_K^0$")
    ax.legend(fontsize=7.0, loc="lower right")
    ax.set_title("Writing duration sets reliability and energetic load")
    return savefig(fig, "fig3_speed_reliability")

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

def make_fig5_cascade():
    rows = load_csv("exp4_cascade_matched.csv")
    d = {r["arch"]: r for r in rows}
    direct = float(d["direct"]["W_mean"]); direct_sd = float(d["direct"]["W_mean_sd"])
    casc_s1 = float(d["cascade"]["W_stage1_mean"]); casc_s2 = float(d["cascade"]["W_stage2_mean"])
    casc_tot = casc_s1 + casc_s2; casc_sd = float(d["cascade"]["W_mean_sd"])
    Q_d = float(d["direct"]["Q_mean"]); Q_c = float(d["cascade"]["Q_mean"])
    p_d = float(d["direct"]["p_success"]); p_c = float(d["cascade"]["p_success"])
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.bar([0], [direct], width=0.55, color=C[0], yerr=[direct_sd], capsize=3, label="direct: write")
    ax.bar([1], [casc_s1], width=0.55, color=C[1], label="cascade: fast write")
    ax.bar([1], [casc_s2], width=0.55, bottom=[casc_s1], color=C[2], yerr=[casc_sd], capsize=3,
           label="cascade: consolidation")
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"direct\np={p_d:.2f}", f"cascade\np={p_c:.2f}"])
    ax.set_ylabel(r"mean work $\langle W\rangle$ ($k_BT$)")
    ax.set_title("Cascaded writing redistributes work at matched reliability")
    ax.set_ylim(0, max(direct, casc_tot) * 1.22)
    ax.annotate(f"$Q_{{diss}}$={Q_d:.2f}", (0, direct), xytext=(0, 5),
                textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.annotate(f"$W$={casc_tot:.2f}; $Q_{{diss}}$={Q_c:.2f}", (1, casc_tot),
                xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.legend(fontsize=8)
    return savefig(fig, "fig5_cascade_matched")

def make_fig6_quasistatic():
    rows = sorted(load_csv("validation_quasistatic.csv"), key=lambda r: float(r["tau"]))
    tau = col(rows, "tau"); Q = col(rows, "Q_mean"); Qs = col(rows, "Q_mean_sd")
    slope = float(rows[0]["loglog_tail_slope"]) if "loglog_tail_slope" in rows[0] else np.nan
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    ax.errorbar(tau, Q, yerr=Qs, marker="o", ms=4, lw=1.8, color=C[3], capsize=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    idx = min(3, len(Q) - 1)
    ax.plot(tau, Q[idx] * tau[idx] / tau, ls="--", color="gray", lw=1.2, label=r"$\propto 1/\tau$ guide")
    ax.set_xlabel(r"protocol duration $\tau$ (simulation units)")
    ax.set_ylabel(r"mean dissipated heat $\langle Q\rangle$ ($k_BT$)")
    ax.set_title(f"Slow-protocol heat decreases toward zero\nlog-log tail slope ~ {slope:.2f}")
    ax.legend(fontsize=8)
    return savefig(fig, "fig6_quasistatic")

def make_fig8_energy_ladder():
    rows = load_csv("feasibility_ladder.csv")
    names = [r["quantity"] for r in rows]
    E = col(rows, "energy_J")
    short = [n.replace(", per", "\nper")
              .replace("Integrated ", "Integrated\n")
              .replace("Electronic memory write, ", "Electronic memory\n")
              .replace("Generalized Landauer floor, ", "GLB floor\n")
              .replace("Simulated heat, ", "Simulated heat\n")
             for n in names]
    order = np.argsort(E)
    colors = [C[k % len(C)] for k in range(len(E))]
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    y = np.arange(len(E))
    ax.barh(y, E[order], color=[colors[i] for i in order], log=True)
    ax.set_yticks(y); ax.set_yticklabels([short[i] for i in order], fontsize=6.8)
    ax.set_xlabel("energy (J, log scale)")
    ax.set_title("Energy ladder: where rewriting sits relative to signaling")
    for yi, i in enumerate(order):
        ax.text(E[i] * 1.35, yi, f"{E[i]:.1e}", va="center", fontsize=6.8)
    ax.set_xlim(1e-22, 1e-3)
    return savefig(fig, "fig8_energy_ladder")

def make_fig7_protocol_isosuccess():
    rows = load_csv("exp6_protocol_isosuccess.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.1))
    styles = {"linear": ("o", "-", C[6], "Linear ramp"),
              "jump_crawl": ("s", "-", C[0], "Jump-crawl-jump (Schmiedl-Seifert)"),
              "s_curve": ("^", "-", C[1], "S-curve (triangular vel.)")}
    for shape, (mk, ls, cc, lab) in styles.items():
        rr = sorted([r for r in rows if r["shape"] == shape], key=lambda r: float(r["tau"]))
        if not rr:
            continue
        valid = np.abs(col(rr, "target_error")) <= 0.01
        rr = [r for r, keep in zip(rr, valid) if keep]
        if not rr:
            continue
        tau = col(rr, "tau")
        ax[0].errorbar(tau, col(rr, "Q_mean"), yerr=col(rr, "Q_mean_sd"),
                       marker=mk, ls=ls, color=cc, capsize=2, ms=4, lw=1.6, label=lab)
        ax[1].plot(tau, col(rr, "lam_star"), marker=mk, ls=ls,
                   color=cc, ms=4, lw=1.6, label=lab)
    ax[0].set_xscale("log"); ax[0].set_xlabel(r"drive duration $\tau_{drive}$ ($t_0$)")
    ax[0].set_ylabel(r"post-release heat $\langle Q\rangle$ ($k_BT$)")
    ax[0].set_title(r"Independent cost near $p_{\mathrm{success}}=90\%$")
    ax[0].legend(fontsize=7.2)
    ax[1].set_xscale("log"); ax[1].set_xlabel(r"drive duration $\tau_{drive}$ ($t_0$)")
    ax[1].set_ylabel(r"required drive $\lambda^\ast_{\max}$")
    ax[1].set_title(r"Drive needed for $90\%$"); ax[1].legend(fontsize=7.2)
    return savefig(fig, "fig7_protocol_isosuccess")

def make_all_figures():
    log("== Generating figures ==")
    paths = []
    for fn in [make_fig1_setup, make_fig2_reliability_cost, make_fig3_speed,
               make_fig4_barrier, make_fig5_cascade, make_fig6_quasistatic,
               make_fig7_protocol_isosuccess, make_fig8_energy_ladder]:
        p = fn(); paths.append(p); log(f"Wrote {p}")
    return paths


def make_contact_sheet(paths):
    ncols = 2
    nrows = int(np.ceil(len(paths) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, path in zip(axes, paths):
        ax.imshow(plt.imread(path))
        ax.set_title(os.path.basename(path), fontsize=10)
        ax.axis("off")
    for ax in axes[len(paths):]:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(FIG, "figures_contact_sheet.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    log(f"Wrote {out}")
    return out


def _tex_sci(value, sig=2):
    if value == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(value))))
    coefficient = value / (10.0 ** exponent)
    return f"{coefficient:.{sig}g}\\times10^{{{exponent}}}"


def write_generated_tex():
    """Write manuscript numbers from the final CSVs to prevent text drift."""
    ratio_rows = load_csv("feasibility_ratios.csv")
    ratios = {r["quantity"]: float(r["value"]) for r in ratio_rows}
    casc = {r["arch"]: r for r in load_csv("exp4_cascade_matched.csv")}
    barrier = load_csv("exp3_barrier_lifetime.csv")
    speed = load_csv("exp2_speed_reliability.csv")
    sens = load_csv("sensitivity_ratio.csv")
    protocol = load_csv("exp6_protocol_isosuccess.csv")
    timescale = load_csv("intrinsic_timescales.csv")[0]
    exp1sum = load_csv("exp1b_target_summary.csv")

    p_barrier = col(barrier, "p_success")
    q_barrier = col(barrier, "Q_mean")
    life = col(barrier, "tau_life_proxy")
    speed_p = col(speed, "p_success")
    speed_tau = col(speed, "tau")
    imax = int(np.nanargmax(speed_p))
    sens_vals = np.array([[float(v) for k, v in r.items()
                           if k.startswith("frac_")] for r in sens])

    spreads = []
    for t in sorted(set(float(r["tau"]) for r in protocol)):
        sub = [r for r in protocol if float(r["tau"]) == t
               and abs(float(r["target_error"])) <= 0.01]
        if len(sub) >= 2:
            qs = np.array([float(r["Q_mean"]) for r in sub])
            spreads.append(float(qs.max() - qs.min()))
    max_spread = max(spreads) if spreads else np.nan
    exp1_valid = [r for r in exp1sum if np.isfinite(float(r["Q_at_target"])) and abs(float(r["target_error"])) <= 0.02]
    fastest = min(exp1_valid, key=lambda r: float(r["tau"]))
    tau2 = min(exp1_valid, key=lambda r: abs(float(r["tau"]) - 2.0))

    commands = {
        "TZero": f"{float(timescale['t0']):.3g}",
        "WellRelaxTau": f"{float(timescale['tau_well']):.4f}",
        "KramersTauZero": f"{float(timescale['tau_kramers']):.2f}",
        "KramersOverWell": f"{float(timescale['tau_kramers'])/float(timescale['tau_well']):.1f}",
        "FastestTau": f"{float(fastest['tau']):.3g}",
        "FastQAtNinety": f"{float(fastest['Q_at_target']):.1f}",
        "FastWAtNinety": f"{float(fastest['W_at_target']):.1f}",
        "TauTwoQAtNinety": f"{float(tau2['Q_at_target']):.2f}",
        "TauTwoWAtNinety": f"{float(tau2['W_at_target']):.2f}",
        "RewriteSignalFraction": _tex_sci(ratios["rewrite_fraction_of_signaling"]),
        "RewriteSignalPercent": f"{ratios['rewrite_fraction_percent']:.3g}\\%",
        "RewriteHourJ": _tex_sci(ratios["rewrite_per_neuron_hour_J"]),
        "SignalHourJ": _tex_sci(ratios["signaling_per_neuron_hour_J"]),
        "QSimKT": f"{ratios['sim_heat_per_write_kT']:.2f}",
        "QSimJ": _tex_sci(ratios["sim_heat_per_write_J"]),
        "QSimRewriteRatio": _tex_sci(ratios["sim_heat_fraction_of_rewrite"]),
        "LandauerRewriteRatio": _tex_sci(ratios["landauer_fraction_of_biosynthetic_rewrite"]),
        "DirectP": f"{float(casc['direct']['p_success']):.3f}",
        "CascadeP": f"{float(casc['cascade']['p_success']):.3f}",
        "DirectQ": f"{float(casc['direct']['Q_mean']):.2f}",
        "CascadeQ": f"{float(casc['cascade']['Q_mean']):.2f}",
        "BarrierPMin": f"{np.nanmin(p_barrier):.3f}",
        "BarrierPMax": f"{np.nanmax(p_barrier):.3f}",
        "BarrierQMin": f"{np.nanmin(q_barrier):.2f}",
        "BarrierQMax": f"{np.nanmax(q_barrier):.2f}",
        "BarrierLifeFactor": f"{life[-1] / life[0]:.1f}",
        "SpeedPMax": f"{speed_p[imax]:.3f}",
        "SpeedTauMax": f"{speed_tau[imax]:.2f}",
        "SpeedTauOverWell": f"{speed_tau[imax]/float(timescale['tau_well']):.1f}",
        "SensitivityPctMin": f"{np.nanmin(sens_vals):.4f}\\%",
        "SensitivityPctMax": f"{np.nanmax(sens_vals):.3f}\\%",
        "ProtocolHeatSpreadMax": f"{max_spread:.2f}" if np.isfinite(max_spread) else "n/a",
        "ProtocolReleaseTime": f"{ISO_RELEASE:g}",
        "ProtocolReadTime": f"{ISO_READ:g}",
    }
    path = os.path.join(BASE, "generated_values.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by memory_thermo_v13_COLAB.py; do not edit manually.\n")
        for name, value in commands.items():
            f.write(f"\\providecommand{{\\{name}}}{{\\ensuremath{{{value}}}}}\n")
    log(f"Wrote {path}")

# -----------------------------
# PROVENANCE METADATA
# -----------------------------
def write_meta():
    # A source-file hash is available when executed as a .py script.  When the
    # When pasted into a notebook cell there is no standalone source path, so provenance
    # records the interactive execution instead of hashing a source file.
    if SCRIPT_PATH is not None and os.path.isfile(SCRIPT_PATH):
        with open(SCRIPT_PATH, "rb") as f:
            script_hash = hashlib.sha256(f.read()).hexdigest()
    else:
        script_hash = "interactive-notebook-no-source-file"
    meta = {"seed": RNG_SEED, "FAST_MODE": FAST_MODE, "SMOKE_MODE": SMOKE_MODE, "N_ENS": N_ENS, "REPS": REPS, "DT": DT,
            "version": ("v13_smoke_core" if SMOKE_MODE else ("v13_fast_reduced" if FAST_MODE else "v13_archival_full")),
            "model": "U(w;lambda)=a(w^2-b^2)^2-lambda*w",
            "dynamics": "overdamped Langevin, Euler-Maruyama, Stratonovich (midpoint) work",
            "units": "kBT=1, mobility=1, b=1; t0=b^2/(mu*kBT)=1",
            "intrinsic_timescales": intrinsic_timescales(a=1.5, b=1.0),
            "protocol_shape_release_time": ISO_RELEASE,
            "protocol_shape_read_time": ISO_READ,
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy_available": HAVE_SCIPY,
            "matplotlib": matplotlib.__version__,
            "joblib_available": HAVE_JOBLIB, "n_jobs": N_JOBS,
            "generated_at": datetime.now().astimezone().isoformat(),
            "script_sha256": script_hash}
    with open(os.path.join(DATA, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

def make_results_zip():
    """Create a single ZIP beside the output folder for easy Colab download."""
    zip_base = BASE.rstrip(os.sep)
    zip_path = zip_base + ".zip"
    if os.path.exists(zip_path):
        os.remove(zip_path)
    shutil.make_archive(zip_base, "zip", root_dir=BASE)
    log(f"Wrote {zip_path}")
    return zip_path


# -----------------------------
# RUN EVERYTHING
# -----------------------------
def run_all():
    reset_log()
    log(f"Output folder: {BASE}")
    log(f"SMOKE_MODE={SMOKE_MODE}, FAST_MODE={FAST_MODE}, N_ENS={N_ENS}, "
        f"REPS={REPS}, DT={DT}, SciPy={HAVE_SCIPY}, Joblib={HAVE_JOBLIB}, N_JOBS={N_JOBS}")
    write_intrinsic_timescales()
    dt_convergence_check()
    exp1b_overwrite()
    exp2_speed()

    if SMOKE_MODE:
        paths = [make_fig1_setup(), make_fig2_reliability_cost(), make_fig3_speed()]
        make_contact_sheet(paths)
        write_meta()
        make_results_zip()
        log("SMOKE CORE DONE. Run without MEMORY_THERMO_SMOKE for the manuscript outputs.")
        return BASE

    exp3_barrier()
    exp4_cascade()
    validation_quasistatic()
    feasibility_analysis()
    sensitivity_analysis()
    exp6_protocol_shapes()
    write_generated_tex()
    fig_paths = make_all_figures()
    make_contact_sheet(fig_paths)
    write_meta()
    make_results_zip()
    log("ALL DONE.")
    if IN_COLAB_OR_NOTEBOOK:
        for p in fig_paths:
            display(Image(filename=p))
    return BASE

if __name__ == "__main__":
    output_dir = run_all()
    print("\nFinished. Outputs in:", BASE)
