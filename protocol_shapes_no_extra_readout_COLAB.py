#!/usr/bin/env python3
"""Protocol-shape experiment for the memory-writing manuscript.

Purpose
-------
Re-run ONLY the control-shape comparison after Mark van Rossum's comment about
whether an additional unbiased readout window is needed once the control has
returned to zero.

Minimal change relative to the V13/V14 experiment:
  * keep the five control shapes;
  * keep the same common release interval;
  * start that release from the ACTUAL final value of each drive;
  * remove the separate unbiased readout window entirely;
  * calibrate p_success = 0.90 at the END OF THE COMMON RELEASE, when lambda=0;
  * leave every other paper experiment untouched.

Why keep the common release interval?
-------------------------------------
Linear, constant, S-curve and jump-crawl-jump end the drive at non-zero
control and therefore need a release to return lambda to zero. The symmetric
triangular pulse already ends at zero, so during that same interval it simply
evolves unbiased. Keeping the interval common gives all five schedules the
same observation deadline. The ONLY removed element is the extra readout
window that used to follow this common release.

Full production run (for paper):
    python protocol_shapes_no_extra_readout_COLAB.py

Fast debug run (NOT for paper):
    MEMORY_THERMO_FAST=1 python protocol_shapes_no_extra_readout_COLAB.py

Smoke test (syntax/logic only; NOT for paper):
    MEMORY_THERMO_SMOKE=1 python protocol_shapes_no_extra_readout_COLAB.py

Outputs:
    protocol_shapes_no_readout_outputs/
        data/exp6_protocol_isosuccess_no_readout.csv
        data/tuning_exp6_protocol_isosuccess_no_readout.csv
        figures/fig5_protocol_shapes_no_readout.png
        figures/fig5_protocol_shapes_no_readout.pdf
        generated_values_protocol_shapes_no_readout.tex
        run.log
        protocol_shapes_no_readout_outputs.zip

The numerical scheme and calibration logic are inherited from the V13
experiment: Euler-Maruyama dynamics, midpoint parameter work, independent
calibration/evaluation streams, and the same physical parameters.
"""

import os
import csv
import zlib
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# RUN MODE / OUTPUT
# -----------------------------------------------------------------------------
FAST_MODE = os.environ.get("MEMORY_THERMO_FAST", "0") == "1"
SMOKE_MODE = os.environ.get("MEMORY_THERMO_SMOKE", "0") == "1"

ROOT = Path(os.environ.get("MEMORY_THERMO_OUTPUT", "protocol_shapes_no_readout_outputs"))
DATA = ROOT / "data"
FIG = ROOT / "figures"
DATA.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "run.log"

RNG_SEED = 20260607

if SMOKE_MODE:
    DT = 0.008
    N_ENS = 300
    REPS = 2
elif FAST_MODE:
    DT = 0.005
    N_ENS = 1200
    REPS = 4
else:
    DT = 0.003
    N_ENS = 3000
    REPS = 6


def reset_log():
    LOG.write_text("Protocol-shape no-extra-readout run\n", encoding="utf-8")


def log(msg):
    print(msg)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def seed_from(tag, rep=0):
    base = zlib.crc32(str(tag).encode("utf-8")) & 0xFFFFFFFF
    ss = np.random.SeedSequence([RNG_SEED, base, int(rep)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


# -----------------------------------------------------------------------------
# MODEL
# -----------------------------------------------------------------------------
def U(w, a, b, lam):
    return a * (w * w - b * b) ** 2 - lam * w


def Uprime(w, a, b, lam):
    return 4.0 * a * w * (w * w - b * b) - lam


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


# -----------------------------------------------------------------------------
# EXPERIMENT 6 PARAMETERS
# -----------------------------------------------------------------------------
# U=a(w^2-b^2)^2. With a=1 and b=5^(1/4), the zero-control barrier is 5 kBT.
ISO_A = 1.0
ISO_B = 5.0 ** 0.25
ISO_TARGET = 0.90

# Preserve the common V13/V14 release interval.
# IMPORTANT: there is NO separate readout window in this revision.
ISO_RELEASE = 1.0
ISO_READ = 0.0

ISO_SHAPES = ["linear", "constant", "triangular", "jump_crawl", "s_curve"]

if SMOKE_MODE:
    ISO_TAUS = np.array([3.0, 9.4868329805])
    ISO_LAMS = np.linspace(1.2, 10.0, 7)
    ISO_TUNE_NENS = 220
    ISO_TUNE_REPS = 1
    ISO_EVAL_NENS = 300
    ISO_EVAL_REPS = 2
elif FAST_MODE:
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


# -----------------------------------------------------------------------------
# CONTROL SHAPES
# -----------------------------------------------------------------------------
def shape_lambda(shape, lam_max, n_steps):
    """Drive segment lambda(t)=lambda_max*g(t/tau_drive).

    Endpoint jumps follow the existing V13/V15 implementation so parameter
    work is included through the discrete change in lambda.
    """
    s = np.linspace(0.0, 1.0, n_steps + 1)

    if shape == "linear":
        lam = lam_max * s

    elif shape == "constant":
        lam = np.full(n_steps + 1, lam_max, dtype=float)
        lam[0] = 0.0  # explicit 0 -> lambda_max onset

    elif shape == "triangular":
        lam = np.where(
            s <= 0.5,
            2.0 * lam_max * s,
            2.0 * lam_max * (1.0 - s),
        )
        lam[0] = 0.0
        lam[-1] = 0.0

    elif shape == "jump_crawl":
        jf = 0.25
        lam = np.linspace(lam_max * jf, lam_max * (1.0 - jf), n_steps + 1)
        lam[0] = 0.0
        lam[-1] = lam_max

    elif shape == "s_curve":
        lam = np.where(
            s <= 0.5,
            2.0 * lam_max * s**2,
            lam_max * (1.0 - 2.0 * (1.0 - s) ** 2),
        )

    else:
        raise ValueError(f"unknown shape: {shape}")

    return lam


def complete_shape_protocol(shape, lam_max, tau_drive, dt):
    """Drive + common release; NO extra unbiased readout window.

    The release starts from the ACTUAL endpoint of the drive. Therefore:
      * linear/constant/S/jump-crawl: nonzero endpoint -> linear ramp to zero;
      * triangular: endpoint is already zero -> it remains zero for the same
        common release interval.

    Success is evaluated at the end of this common release interval.
    """
    n_drive = max(4, int(round(float(tau_drive) / dt)))
    n_release = max(2, int(round(float(ISO_RELEASE) / dt)))

    drive = shape_lambda(shape, lam_max, n_drive)
    release = np.linspace(float(drive[-1]), 0.0, n_release + 1)[1:]

    protocol = np.concatenate([drive, release])
    # Sanity: observation occurs with zero control.
    if abs(float(protocol[-1])) > 1e-12:
        raise RuntimeError("protocol does not end at lambda=0")
    return protocol


# -----------------------------------------------------------------------------
# STOCHASTIC DYNAMICS / THERMODYNAMIC ACCOUNTING
# -----------------------------------------------------------------------------
def run_protocol_ensemble(lam, a, b, n_ens, dt, seed,
                          kT=1.0, mu=1.0, start="left"):
    rng = np.random.default_rng(seed)
    n_steps = len(lam) - 1
    dlam = np.diff(lam)

    w = initialize_w(rng, n_ens, a, b, kT=kT, start=start)
    U_initial = U(w, a, b, lam[0])
    W = np.zeros(n_ens, dtype=float)
    sqrt2 = np.sqrt(2.0 * mu * kT * dt)

    for k in range(n_steps):
        force = -Uprime(w, a, b, lam[k])
        w_next = w + mu * force * dt + sqrt2 * rng.standard_normal(n_ens)
        # Same midpoint/Stratonovich parameter-work discretization as V13.
        W += -0.5 * (w + w_next) * dlam[k]
        w = w_next

    dU = U(w, a, b, lam[-1]) - U_initial
    Q = W - dU
    succ = w > 0.0

    return {
        "p_success": float(succ.mean()),
        "W_mean": float(W.mean()),
        "Q_mean": float(Q.mean()),
        "dU_mean": float(dU.mean()),
        "Q_succ": float(Q[succ].mean()) if succ.any() else np.nan,
    }


def batched_shape_protocol(shape, tau, lam_max, reps, n_ens, tag):
    vals = []
    lam = complete_shape_protocol(shape, lam_max, tau, DT)

    for rep in range(reps):
        vals.append(
            run_protocol_ensemble(
                lam,
                ISO_A,
                ISO_B,
                n_ens,
                DT,
                seed=seed_from(("iso_no_readout", tag, shape, tau, lam_max), rep),
                start="left",
            )
        )

    out = {
        "shape": shape,
        "tau": float(tau),
        "lam_max": float(lam_max),
        "release_duration": float(ISO_RELEASE),
        "readout_duration": 0.0,
        "total_duration": float(tau + ISO_RELEASE),
    }

    for key in ["p_success", "W_mean", "Q_mean", "dU_mean", "Q_succ"]:
        arr = np.asarray([v[key] for v in vals], dtype=float)
        out[key] = float(np.nanmean(arr))
        out[key + "_sd"] = (
            float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0
        )

    return out


# -----------------------------------------------------------------------------
# CALIBRATION
# -----------------------------------------------------------------------------
def monotone_target_lambda(records, target):
    records = sorted(records, key=lambda r: r["lam_max"])
    lams = np.asarray([r["lam_max"] for r in records], dtype=float)
    ps = np.asarray([r["p_success"] for r in records], dtype=float)
    ps_mono = np.maximum.accumulate(ps)

    if not (ps_mono[0] <= target <= ps_mono[-1]):
        return np.nan

    unique_p, unique_idx = np.unique(ps_mono, return_index=True)
    if len(unique_p) < 2:
        return np.nan

    return float(np.interp(target, unique_p, lams[unique_idx]))


def dump_csv(filename, rows, fields):
    path = DATA / filename
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    log(f"Wrote {path} ({len(rows)} rows)")


def exp6_protocol_shapes_no_readout():
    log("== Experiment 6 revised: matched success at end of common release; no extra readout ==")
    log(
        f"mode: SMOKE={SMOKE_MODE}, FAST={FAST_MODE}, DT={DT}, "
        f"N_ENS={N_ENS}, REPS={REPS}, release={ISO_RELEASE}, readout=0"
    )

    rows = []
    tuning_rows = []

    for shape in ISO_SHAPES:
        for tau in ISO_TAUS:
            coarse = []

            for lm in ISO_LAMS:
                r = batched_shape_protocol(
                    shape,
                    float(tau),
                    float(lm),
                    ISO_TUNE_REPS,
                    ISO_TUNE_NENS,
                    tag=f"coarse_{shape}_{tau:.6f}_{lm:.6f}",
                )
                tuning_rows.append(
                    {
                        **r,
                        "phase": "coarse",
                        "target": ISO_TARGET,
                        "reps": ISO_TUNE_REPS,
                        "n_ens": ISO_TUNE_NENS,
                    }
                )
                coarse.append({"lam_max": r["lam_max"], "p_success": r["p_success"]})

            lam_star = monotone_target_lambda(coarse, ISO_TARGET)
            if not np.isfinite(lam_star):
                log(f"  {shape:11s} tau={tau:6.2f}: target not bracketed")
                continue

            # Dedicated calibration streams.
            for attempt in range(2):
                cal_reps = 2 if (FAST_MODE or SMOKE_MODE) else 3
                cal_n = 500 if SMOKE_MODE else (900 if FAST_MODE else 1600)
                cal = batched_shape_protocol(
                    shape,
                    float(tau),
                    lam_star,
                    cal_reps,
                    cal_n,
                    tag=f"cal_{attempt}_{shape}_{tau:.6f}",
                )
                tuning_rows.append(
                    {
                        **cal,
                        "phase": f"calibration_{attempt+1}",
                        "target": ISO_TARGET,
                        "reps": cal_reps,
                        "n_ens": cal_n,
                    }
                )

                if abs(cal["p_success"] - ISO_TARGET) <= 0.003:
                    break

                near = sorted(coarse, key=lambda r: abs(r["lam_max"] - lam_star))[:5]
                x = np.asarray([r["lam_max"] for r in near])
                y = np.asarray([r["p_success"] for r in near])
                slope = np.polyfit(x, y, 1)[0] if len(np.unique(x)) >= 2 else np.nan
                if not np.isfinite(slope) or slope <= 0.005:
                    break

                delta = np.clip((ISO_TARGET - cal["p_success"]) / slope, -0.6, 0.6)
                lam_star = float(np.clip(lam_star + delta, ISO_LAMS[0], ISO_LAMS[-1]))

            # Independent final evaluation. A miss can trigger a fresh retune,
            # but a final row never tunes on its own random stream.
            final = None
            for eval_attempt in range(3):
                final = batched_shape_protocol(
                    shape,
                    float(tau),
                    lam_star,
                    ISO_EVAL_REPS,
                    ISO_EVAL_NENS,
                    tag=f"independent_final_{eval_attempt+1}_{shape}_{tau:.6f}",
                )
                error = final["p_success"] - ISO_TARGET

                if abs(error) <= 0.0095 or eval_attempt == 2:
                    break

                tuning_rows.append(
                    {
                        **final,
                        "phase": f"validation_retry_{eval_attempt+1}",
                        "target": ISO_TARGET,
                        "reps": ISO_EVAL_REPS,
                        "n_ens": ISO_EVAL_NENS,
                    }
                )

                near = sorted(coarse, key=lambda r: abs(r["lam_max"] - lam_star))[:5]
                x = np.asarray([r["lam_max"] for r in near])
                y = np.asarray([r["p_success"] for r in near])
                slope = np.polyfit(x, y, 1)[0] if len(np.unique(x)) >= 2 else np.nan
                if not np.isfinite(slope) or slope <= 0.005:
                    slope = 0.02
                delta = np.clip(-error / slope, -0.4, 0.4)
                lam_star = float(np.clip(lam_star + delta, ISO_LAMS[0], ISO_LAMS[-1]))

            final["n_batches"] = ISO_EVAL_REPS
            final["lam_star"] = lam_star
            final["target_error"] = final["p_success"] - ISO_TARGET
            rows.append(final)

            status = "OK" if abs(final["target_error"]) <= 0.01 else "CHECK"
            log(
                f"  {shape:11s} tau={tau:6.2f} lam*={lam_star:5.3f} "
                f"p={final['p_success']:.3f} Q={final['Q_mean']:.3f} [{status}]"
            )

    fields_final = [
        "shape", "tau", "release_duration", "readout_duration", "total_duration",
        "n_batches", "lam_star", "p_success", "p_success_sd", "target_error",
        "W_mean", "W_mean_sd", "Q_mean", "Q_mean_sd", "dU_mean", "dU_mean_sd",
        "Q_succ", "Q_succ_sd",
    ]
    fields_tune = [
        "shape", "tau", "release_duration", "readout_duration", "total_duration",
        "phase", "target", "lam_max", "p_success", "p_success_sd",
        "W_mean", "W_mean_sd", "Q_mean", "Q_mean_sd", "dU_mean", "dU_mean_sd",
        "Q_succ", "Q_succ_sd", "reps", "n_ens",
    ]

    dump_csv("exp6_protocol_isosuccess_no_readout.csv", rows, fields_final)
    dump_csv("tuning_exp6_protocol_isosuccess_no_readout.csv", tuning_rows, fields_tune)

    log("  -- no-extra-readout shape spread (accepted independent final heat) --")
    for t in sorted(set(r["tau"] for r in rows)):
        sub = [r for r in rows if r["tau"] == t and abs(r["target_error"]) <= 0.01]
        if len(sub) < 2:
            continue
        qs = np.asarray([r["Q_mean"] for r in sub])
        log(f"     tau={t:6.2f}  dQ={qs.max()-qs.min():.3f} kT")

    return rows


# -----------------------------------------------------------------------------
# FIGURE / GENERATED VALUES
# -----------------------------------------------------------------------------
LABEL = {
    "linear": "Linear ramp",
    "constant": "Constant",
    "triangular": "Triangular",
    "jump_crawl": "Jump-crawl-jump",
    "s_curve": "S-curve",
}
MARKER = {
    "linear": "o",
    "constant": "v",
    "triangular": "D",
    "jump_crawl": "s",
    "s_curve": "^",
}


def normalized_schedule(shape, s):
    if shape == "linear":
        return s
    if shape == "constant":
        out = np.ones_like(s)
        out[0] = 0.0
        return out
    if shape == "triangular":
        return np.where(s <= 0.5, 2.0 * s, 2.0 * (1.0 - s))
    if shape == "jump_crawl":
        out = 0.25 + 0.5 * s
        out[0] = 0.0
        out[-1] = 1.0
        return out
    if shape == "s_curve":
        return np.where(s <= 0.5, 2.0 * s**2, 1.0 - 2.0 * (1.0 - s) ** 2)
    raise ValueError(shape)


def make_figure(rows):
    accepted = [r for r in rows if abs(float(r["target_error"])) <= 0.01]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
    ax0, ax1, ax2 = axes

    s = np.linspace(0.0, 1.0, 801)
    for shape in ISO_SHAPES:
        ax0.plot(s, normalized_schedule(shape, s), lw=1.5, label=LABEL[shape])
    ax0.set_xlabel(r"$s=t/\tau_{\rm d}$")
    ax0.set_ylabel(r"$\lambda/\lambda_{\max}$")
    ax0.set_title("A  Control schedules", loc="left", fontweight="bold")
    ax0.legend(frameon=False, fontsize=7)

    # Convert the raw simulation time to t0 for this b, as in the V14 figure code.
    t0_shape = ISO_B**2

    spread = {}
    for shape in ISO_SHAPES:
        sub = sorted(
            [r for r in accepted if r["shape"] == shape],
            key=lambda r: float(r["tau"]),
        )
        if not sub:
            continue
        tau = np.asarray([float(r["tau"]) for r in sub]) / t0_shape
        q = np.asarray([float(r["Q_mean"]) for r in sub])
        qsd = np.asarray([float(r["Q_mean_sd"]) for r in sub])
        lam = np.asarray([float(r["lam_star"]) for r in sub]) * ISO_B

        ax1.errorbar(
            tau, q, yerr=qsd,
            marker=MARKER[shape], ms=3.5, lw=1.3, capsize=1.5,
            label=LABEL[shape],
        )
        ax2.plot(tau, lam, marker=MARKER[shape], ms=3.5, lw=1.3, label=LABEL[shape])

        for tt, qq in zip(tau, q):
            spread.setdefault(round(float(tt), 3), []).append(float(qq))

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xlabel(r"drive duration $\tau_{\rm d}/t_0$")

    ax1.set_ylabel(r"heat at end of release, $\langle Q\rangle/k_BT$")
    ax1.set_title(r"B  Heat at $p\simeq0.90$", loc="left", fontweight="bold")

    ax2.set_ylabel(r"required $\lambda^{*}b/k_BT$")
    ax2.set_title("C  Control needed", loc="left", fontweight="bold")
    ax2.legend(frameon=False, fontsize=7)

    for ax in axes:
        ax.grid(alpha=0.25)

    fig.tight_layout()
    png = FIG / "fig5_protocol_shapes_no_readout.png"
    pdf = FIG / "fig5_protocol_shapes_no_readout.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    log(f"Wrote {png}")
    log(f"Wrote {pdf}")

    diffs = [max(v) - min(v) for v in spread.values() if len(v) >= 2]
    values = {
        "ShapeTauMin": f"{float(ISO_TAUS.min()) / t0_shape:.1f}",
        "ShapeTauMax": f"{float(ISO_TAUS.max()) / t0_shape:.0f}",
        "ShapeReleaseTZero": f"{ISO_RELEASE / t0_shape:.2f}",
        "ShapeReadTime": "0",
        "ShapeCount": str(len(ISO_SHAPES)),
        "ShapeSpreadMax": f"{max(diffs):.2f}" if diffs else "nan",
        "ShapeSpreadMin": f"{min(diffs):.2f}" if diffs else "nan",
    }

    # Add short/long accepted heat per shape for manuscript inspection.
    for shape in ISO_SHAPES:
        sub = sorted(
            [r for r in accepted if r["shape"] == shape],
            key=lambda r: float(r["tau"]),
        )
        if sub:
            key = "".join(part.capitalize() for part in shape.split("_"))
            values[f"Shape{key}QShort"] = f"{float(sub[0]['Q_mean']):.2f}"
            values[f"Shape{key}QLong"] = f"{float(sub[-1]['Q_mean']):.2f}"
            values[f"Shape{key}LamShort"] = f"{float(sub[0]['lam_star']) * ISO_B:.2f}"
            values[f"Shape{key}LamLong"] = f"{float(sub[-1]['lam_star']) * ISO_B:.2f}"

    tex = ROOT / "generated_values_protocol_shapes_no_readout.tex"
    with tex.open("w", encoding="utf-8") as f:
        f.write("% Auto-generated by protocol_shapes_no_extra_readout_COLAB.py\n")
        f.write("% Success is evaluated at the end of the common release; no extra readout window.\n")
        for key in sorted(values):
            f.write(f"\\providecommand{{\\{key}}}{{\\ensuremath{{{values[key]}}}}}\n")
    log(f"Wrote {tex}")


def write_readme():
    txt = f"""Protocol-shape rerun: no extra readout window
================================================

This reruns only the five-shape comparison.

Operational definition used here
--------------------------------
1. Apply the chosen drive for tau_d.
2. Use the SAME release duration for every schedule.
3. The release begins from the actual endpoint of the drive.
4. Triangular already ends at lambda=0, so it stays unbiased during the common release.
5. Measure p_success immediately at the END of that common release.
6. There is NO additional zero-control readout window.

This is the minimal change needed to address Mark's comment while keeping a common
observation deadline across all five control shapes.

Full-run parameters
-------------------
barrier = 5 kBT (a=1, b=5^(1/4))
target p = {ISO_TARGET}
release duration (raw simulation units) = {ISO_RELEASE}
extra readout duration = 0
production N_ENS = 3000, REPS = 6, DT = 0.003

Do not use FAST/SMOKE outputs in the manuscript.
"""
    (ROOT / "README.txt").write_text(txt, encoding="utf-8")


def zip_outputs():
    archive = shutil.make_archive(str(ROOT), "zip", root_dir=str(ROOT))
    log(f"Wrote {archive}")
    return archive


def main():
    reset_log()
    log("Protocol-shape rerun requested after MVR review")
    log("Definition: success at end of common release, no extra unbiased readout window")
    rows = exp6_protocol_shapes_no_readout()
    make_figure(rows)
    write_readme()
    zip_outputs()
    log("DONE")
    print(f"\nFinished. Outputs in: {ROOT.resolve()}")


if __name__ == "__main__":
    main()
