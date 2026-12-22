"""Figures of the paper.  Run from the repository root:  python code/make_figures.py

Every figure is drawn at the width it occupies on the page, so the font sizes below are
the sizes the reader sees.  All data come from ../data; only Fig. 1 re-runs its small
illustrative ensemble.
"""
from pathlib import Path
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.path.abspath(__file__)).parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "code"))
import fp_solver as fp

TEXTWIDTH = 6.5
W_FULL = 0.99 * TEXTWIDTH
W_FIG1 = 0.98 * TEXTWIDTH
W_FIG6 = 0.78 * TEXTWIDTH
P = 0.90
QREF = np.log(2) + P * np.log(P) + (1 - P) * np.log(1 - P)

def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.22, "legend.frameon": False,
        "lines.linewidth": 1.4, "lines.markersize": 4, "savefig.dpi": 300,
    })

COL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

def rows(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def num(rr, key):
    return np.array([float(r[key]) if r[key] not in ("", None) else np.nan for r in rr])

def save(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

def qref(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(2) + p * np.log(p) + (1 - p) * np.log(1 - p)

def title(ax, letter, text):
    ax.set_title(f"{letter}  {text}", loc="left", fontweight="bold")


# ---------------------------------------------------------------- Fig. 1
def fig1():
    import tempfile
    os.environ.setdefault("MEMORY_THERMO_OUTPUT", tempfile.mkdtemp(prefix="v19_fig1_"))
    import memory_thermo_v13_COLAB as eng      # sets its own rcParams on import
    style()
    d = eng.setup_protocol_data(a=1.5, b=1.0, lam_max=4.0, tau=1.0, n_ens=4000,
                                seed=eng.seed_from(("setup_figure",), 0))
    a, b, lam_max = d["a"], d["b"], d["lam_max"]
    t, lam, q, n = d["t"], d["lam"], d["Qmean"], d["n_steps"]
    fig = plt.figure(figsize=(W_FIG1, 3.35))
    outer = fig.add_gridspec(1, 2, width_ratios=[0.85, 1.7], wspace=0.32)
    axA = fig.add_subplot(outer[0, 0])
    w = np.linspace(-2.2, 2.2, 600)
    axA.plot(w, eng.U(w, a, b, 0.0), label=r"$\lambda=0$")
    axA.plot(w, eng.U(w, a, b, lam_max), label=rf"$\lambda={lam_max:g}$")
    axA.set_xlabel(r"memory coordinate $w$")
    axA.set_ylabel(r"potential $U(w;\lambda)$ ($k_BT$)")
    axA.legend(loc="upper center")
    title(axA, "A", "Landscape")
    right = outer[0, 1].subgridspec(2, 1, height_ratios=[0.75, 1.25], hspace=0.55)
    top = right[0].subgridspec(1, 3, wspace=0.12)
    labels = [r"$t=0$", r"$t=\tau/2$", r"$t=\tau$"]
    for j, idx in enumerate([0, n // 2, n]):
        ax = fig.add_subplot(top[0, j])
        ax.hist(d["snapshots"][idx], bins=44, density=True, alpha=0.85, color=COL[0])
        ax.axvline(0, color="0.5", lw=0.8, ls=":")
        ax.set_xlim(-2.4, 2.4); ax.set_xticks([-2, 0, 2]); ax.set_yticks([])
        ax.set_title(labels[j], fontsize=8.5)
        ax.grid(False)
        if j == 0:
            ax.set_ylabel("density")
            ax.text(-0.32, 1.32, "B", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
    axB = fig.add_subplot(right[1, 0])
    axB.plot(t, q, color=COL[0], label=r"cumulative heat $\langle Q(t)\rangle$")
    axB.set_xlabel(r"time $t/t_0$")
    axB.set_ylabel(r"heat ($k_BT$)")
    axB2 = axB.twinx(); axB2.grid(False)
    axB2.spines["right"].set_visible(True)
    axB2.plot(t, lam, ls=":", color="0.4", label=r"control $\lambda(t)$")
    axB2.set_ylabel(r"control $\lambda$"); axB2.set_ylim(bottom=0)
    h1, _ = axB.get_legend_handles_labels(); h2, _ = axB2.get_legend_handles_labels()
    axB2.legend(h1 + h2, [r"heat $\langle Q(t)\rangle$", r"control $\lambda(t)$"],
                loc="upper left", frameon=False)
    save(fig, "fig1_setup_protocol")


# ---------------------------------------------------------------- Fig. 2
BOX = dict(frameon=True, framealpha=1.0, facecolor="white", edgecolor="0.7", fancybox=False)

def fig2():
    sweep = rows("exp1b_overwrite_reliability_cost.csv")
    summ = sorted(rows("exp1b_target_summary.csv"), key=lambda r: float(r["tau"]))
    g15 = sorted([r for r in rows("round3_runs.csv") if r["scan"] == "grey15"], key=lambda r: float(r["tau"]))
    bounds = {float(r["a"]): r for r in rows("finite_time_bounds.csv")}
    durations = [0.01, 0.1, 1.0, 10.0]
    colors = plt.cm.viridis(np.linspace(0.08, 0.88, len(durations)))
    markers = ["o", "s", "^", "D"]
    fig = plt.figure(figsize=(W_FULL, 3.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.25, 1.0], wspace=0.34, hspace=0.62)
    ax = fig.add_subplot(gs[:, 0])
    pp = np.linspace(0.505, 0.999, 300)
    ax.plot(qref(pp), pp, color="0.2", ls="--", lw=1.3, label=r"ideal $Q_{\rm ref}(p)$")
    for i, tau in enumerate(durations):
        rr = sorted([r for r in sweep if np.isclose(float(r["tau"]), tau)], key=lambda r: float(r["Q_mean"]))
        ax.errorbar(num(rr, "Q_mean"), num(rr, "p_success"), yerr=num(rr, "p_success_sd"),
                    marker=markers[i], ms=3.2, lw=1.2, capsize=1.5, color=colors[i],
                    label=rf"$\tau={tau:g}\,t_0$")
    ax.set_xscale("log"); ax.set_xlim(1.5e-3, 5e2); ax.set_ylim(0.48, 1.02)
    ax.set_xlabel(r"mean heat $\langle Q\rangle$ ($k_BT$)")
    ax.set_ylabel(r"write probability $p$")
    title(ax, "A", "Reliability and heat")
    ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.3, **BOX)
    ins = ax.inset_axes([0.15, 0.62, 0.3, 0.32])
    for i, tau in enumerate(durations):
        rr = sorted([r for r in sweep if np.isclose(float(r["tau"]), tau)], key=lambda r: float(r["lam_max"]))
        ins.plot(num(rr, "lam_max"), num(rr, "p_success"), marker=markers[i], ms=2.0, lw=0.9, color=colors[i])
    ins.set_xscale("log"); ins.set_xlim(0.9, 350); ins.set_ylim(0.48, 1.02)
    ins.set_xticks([1, 10, 100]); ins.set_xticklabels(["1", "", "100"])
    ins.set_yticks([0.5, 0.75, 1.0]); ins.set_yticklabels(["0.5", "", "1"])
    ins.tick_params(labelsize=6.5, pad=1, length=2)
    ins.set_xlabel(r"$\lambda_{\max}b/k_BT$", fontsize=7, labelpad=0)
    ins.set_ylabel(r"$p$", fontsize=7, labelpad=-2)
    ins.grid(alpha=0.2)

    ax = fig.add_subplot(gs[0, 1])
    ok = [r for r in summ if abs(float(r["target_error"])) <= 0.01]
    x = num(ok, "tau")
    tt = np.geomspace(0.008, 100, 200)
    ax.plot(tt, QREF + float(bounds[1.5]["W2sq_local_eq"]) / tt, color="0.2", ls="--", lw=1.2,
            label="full-control reference")
    ax.plot(num(g15, "tau"), num(g15, "Q"), "^-", ms=3.2, lw=1.0, color="0.55",
            label=r"heat, $\Delta U=15\,k_BT$")
    ax.errorbar(x, num(ok, "Q_at_target"), yerr=num(ok, "Q_at_target_sd"), marker="o",
                ms=3.6, capsize=1.5, color=COL[0], label=r"heat $Q$")
    ax.errorbar(x, num(ok, "W_at_target"), yerr=num(ok, "W_at_target_sd"), marker="s",
                ms=3.0, ls="--", capsize=1.5, color=COL[1], label=r"work $W$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.3, 5000)
    tesc = fp.escape_time(1.5)
    ax.axvline(1.0 / 12.0, color="0.45", ls=":", lw=1.1)
    ax.axvline(tesc, color="0.45", ls="-.", lw=1.1)
    ax.set_xlabel(r"duration $\tau/t_0$")
    ax.set_ylabel(r"energy ($k_BT$)")
    title(ax, "B", r"Cost at $p=0.9$")
    h, l = ax.get_legend_handles_labels()
    order = [2, 3, 1, 0]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper right", handlelength=1.6,
              fontsize=6.8, borderaxespad=0.2, labelspacing=0.25, **BOX)
    ax.text(1.0 / 12.0 * 0.88, 0.36, r"$\tau_{\rm well}$", rotation=90, va="bottom", ha="right", color="0.3")
    ax.text(tesc * 0.88, 0.36, r"$\tau_{\rm esc}$", rotation=90, va="bottom", ha="right", color="0.3")

    ax = fig.add_subplot(gs[1, 1])
    lam_c = 8 * 1.5 / (3 * np.sqrt(3))
    lam = num(ok, "lambda_at_target")
    below = 0.5 * x * np.minimum(1.0, lam_c / lam)
    ax.plot(x, 0.5 * x, color="0.55", ls="--", lw=1.1, label=r"whole release, $\tau/2$")
    ax.plot(x, below, "o-", ms=3.2, color=COL[2], label=r"below $\lambda_c$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(2e-5, 80)
    ax.set_xlabel(r"duration $\tau/t_0$"); ax.set_ylabel(r"release time ($t_0$)")
    title(ax, "C", "Release")
    ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2, fontsize=6.8, **BOX)
    save(fig, "fig2_reliability_cost")


# ---------------------------------------------------------------- Fig. 3
def fig3():
    d = sorted(rows("exp3_barrier_lifetime.csv"), key=lambda r: float(r["barrier"]))
    f2 = sorted([r for r in rows("round3_runs.csv") if r["scan"] == "fast"], key=lambda r: float(r["a_f"]))
    th = rows("tilt_theory.csv")
    B = num(d, "barrier")
    tesc = np.array([fp.escape_time(a) for a in B])
    bb = np.linspace(0.5, 4, 200)
    te = np.array([fp.escape_time(a) for a in bb])
    b_mem = float(np.interp(6.0, te, bb))            # barrier at which tau_esc = release ramp
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 2.45), gridspec_kw={"wspace": 0.32})
    a = axes[0]
    a.plot(B, tesc, "o-", color=COL[0], label=r"$\tau_{\rm esc}$")
    a.axhline(6, ls="--", lw=1.1, color="0.4", label=r"release of the $12\,t_0$ write")
    a.set_yscale("log"); a.set_xlabel(r"barrier $\Delta U/k_BT$")
    a.set_ylabel(r"escape time $\tau_{\rm esc}/t_0$"); title(a, "A", "Retention")
    a.legend(loc="upper left", handlelength=1.5, **BOX)
    a = axes[1]
    a.errorbar(B, num(d, "Q_mean"), yerr=num(d, "Q_mean_sd"), marker="o", ms=3.4, capsize=1.5, color=COL[1],
               label=r"$\tau=12\,t_0$")
    a.plot(num(f2, "a_f"), num(f2, "Q"), "s-", ms=3.2, color=COL[4], label=r"$\tau=2\,t_0$")
    for scan, ls, lbl in (("barrier", "-", "estimate"), ("barrier2", "--", None)):
        t = [r for r in th if r["scan"] == scan and 4.0 <= float(r["a_f"]) <= 14.2]
        a.plot(num(t, "a_f"), num(t, "W_theory"), color="k", lw=1.0, ls=ls, label=lbl, zorder=4)
    a.set_xlabel(r"barrier $\Delta U/k_BT$"); a.set_ylabel(r"heat $\langle Q\rangle/k_BT$")
    title(a, "B", "Write heat")
    a.legend(loc="upper left", handlelength=1.8, **BOX)
    for a in axes:
        a.axvspan(0, b_mem, color="0.88", lw=0, zorder=0)
        a.set_xlim(0, 14.8)
    save(fig, "fig3_barrier_matched")
    return b_mem


# ---------------------------------------------------------------- Fig. 4 (barrier control)
def tilt_best():
    """Lowest work of the optimised tilt-only protocols (two starts) per (barrier, duration)."""
    best = {}
    for r in rows("tilt_only_opt.csv"):
        if r["protocol"].startswith("opt"):
            k = (round(float(r["a_f"]), 4), round(float(r["tau"]), 4))
            best[k] = min(best.get(k, np.inf), float(r["W"]))
    return best


def fig_barrier_control():
    d = rows("barrier_control_vs_barrier.csv")
    dur = rows("barrier_control_vs_duration.csv")
    ts = [r for r in rows("time_symmetric_bound.csv") if r["start"] == "left"]
    mc = rows("barrier_control_mc_check.csv")
    fam = lambda rr, f: sorted([r for r in rr if r["family"] == f and r.get("Q") not in ("", None)],
                               key=lambda r: (float(r["a_f"]), float(r["tau"])))
    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 4.9), gridspec_kw={"wspace": 0.32, "hspace": 0.5})
    axes = axes.ravel()
    a = axes[0]
    t = [0, 0.25, 0.5, 0.75, 1.0]
    a.plot(t, [1, 0.08, 0.08, 1, 1], color=COL[2], label=r"barrier $a(t)$")
    a.plot(t, [0, 0, 1, 1, 0], color=COL[0], ls="--", label=r"tilt $\lambda(t)$")
    for x in (0.25, 0.5, 0.75):
        a.axvline(x, color="0.7", lw=0.7, ls=":")
    for x, s, y in zip((0.125, 0.375, 0.625, 0.875), ("lower", "tilt", "raise", "release"),
                       (1.06, 1.17, 1.06, 1.17)):
        a.text(x, y, s, ha="center", va="bottom", fontsize=7, color="0.3")
    a.set_xlim(0, 1); a.set_ylim(-0.03, 1.62); a.set_xticks([0, 0.5, 1])
    a.set_yticks([0, 0.5, 1])
    a.set_xlabel(r"time $t/\tau$"); a.set_ylabel("control (scaled)")
    a.legend(loc="upper center", ncol=2, fontsize=7, handlelength=1.6, borderaxespad=0.2, columnspacing=1.0)
    a.grid(False)
    title(a, "A", "Protocol")

    a = axes[1]
    tri, lab = fam(d, "tri"), fam(d, "labile")
    ramps = [fam(d, f) for f in ("ramp_0.25", "ramp_0.1", "ramp_0.05")]
    best = np.min([num(r, "Q") for r in ramps], axis=0)
    te = num(tri, "tau_esc")
    a.plot(te, num(tri, "Q"), "o-", color=COL[0], label="tilt only, triangular")
    a.plot(te, best, "s-", color=COL[1], ms=3.2, label="tilt only, best ramp")
    a.plot(num(lab, "tau_esc"), num(lab, "Q"), "^-", color=COL[2], label="barrier lowered")
    a.plot(num(ts, "tau_esc"), num(ts, "W_tsym_bound"), color=COL[0], ls=":", lw=1.1,
           label="time-symmetric bound")
    a.axhline(QREF, color="0.5", lw=0.9, ls="--")
    a.set_xscale("log"); a.set_ylim(0, 27)
    a.set_xlabel(r"lifetime $\tau_{\rm esc}/t_0$"); a.set_ylabel(r"heat $\langle Q\rangle/k_BT$")
    hB, lB = a.get_legend_handles_labels()
    title(a, "B", r"Heat at $\tau=12\,t_0$")

    a = axes[2]
    for f, c, m, lbl in (("tri", COL[0], "o", "tilt only, triangular"), ("ramp_0.1", COL[1], "s", "tilt only, ramp"),
                         ("labile", COL[2], "^", "barrier lowered")):
        rr = fam(dur, f)
        a.plot(num(rr, "tau"), num(rr, "Q"), marker=m, color=c, ms=3.4, label=lbl)
    a.axhline(QREF, color="0.5", lw=0.9, ls="--")
    a.text(0.55, QREF * 0.93, r"$Q_{\rm ref}(0.9)$", fontsize=7, color="0.35", va="top")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.25, 40)
    a.set_xlabel(r"duration $\tau/t_0$"); a.set_ylabel(r"heat $\langle Q\rangle/k_BT$")
    title(a, "C", r"Heat at $\Delta U=8\,k_BT$")
    a = axes[3]
    rl = [r for r in rows("round3_runs.csv") if r["scan"] == "reliab"]
    for f, c, m, lbl in (("tri", COL[0], "o", None), ("ramp_0.1", COL[1], "s", None), ("labile", COL[2], "^", None)):
        rr = sorted([r for r in rl if r["family"] == f], key=lambda r: float(r["target"]))
        a.plot(1 - num(rr, "target"), num(rr, "Q"), marker=m, ms=3.4, color=c)
    tr = sorted([r for r in rows("tilt_theory.csv") if r["scan"] == "reliab"], key=lambda r: float(r["lam_ratio"]))
    a.plot(1 - num(tr, "lam_ratio"), num(tr, "W_theory"), color="k", lw=1.0, label="tilt-only estimate")
    pe = np.geomspace(0.005, 0.45, 100)
    a.plot(pe, qref(1 - pe), color="0.5", lw=0.9, ls="--")
    a.set_xscale("log"); a.invert_xaxis(); a.set_ylim(0, 15)
    a.set_xlabel(r"error probability $1-p$"); a.set_ylabel(r"heat $\langle Q\rangle/k_BT$")
    a.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2)
    title(a, "D", r"Reliability, $\Delta U=8\,k_BT$")
    fig.legend(hB, lB, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.03),
               handlelength=1.8, columnspacing=1.2)
    save(fig, "fig4_barrier_control")


# ---------------------------------------------------------------- Fig. 5 (three states)
def fig_three_state():
    d15 = sorted(rows("three_state_v15.csv"), key=lambda r: float(r["ratio"]))
    allr = rows("three_state_matched.csv")
    two = [r for r in allr if r["rule"] == "two_state"][0]
    rule = {k: sorted([r for r in allr if r["rule"] == k and r.get("Q") not in ("", None)],
                      key=lambda r: float(r["ratio"])) for k in ("passage", "retention")}
    sty = {"passage": (COL[0], "o", "matched passage time"),
           "retention": (COL[2], "^", "matched memory lifetime")}
    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 4.7), gridspec_kw={"wspace": 0.34, "hspace": 0.5})
    axes = axes.ravel()
    a = axes[0]
    for k, (c, m, lbl) in sty.items():
        a.plot(num(rule[k], "ratio"), num(rule[k], "Q"), marker=m, color=c, label=lbl)
    a.axhline(float(two["Q"]), ls="--", lw=1.2, color="0.3", label="two-state")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1, 60)
    a.set_xlabel(r"barrier ratio $U_L/U_R$"); a.set_ylabel(r"heat at $p=0.90$ ($k_BT$)")
    title(a, "A", "Heat")
    a = axes[1]
    for k, (c, m, lbl) in sty.items():
        a.plot(num(rule[k], "ratio"), num(rule[k], "W_excess"), marker=m, color=c, label=lbl)
    a.axhline(float(two["W_excess"]), ls="--", lw=1.2, color="0.3")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1, 60)
    a.set_xlabel(r"barrier ratio $U_L/U_R$"); a.set_ylabel(r"$W-W_{\rm ref}$ ($k_BT$)")
    title(a, "B", "Excess over own reference")
    a = axes[2]
    for k, (c, m, lbl) in sty.items():
        a.plot(num(rule[k], "ratio"), num(rule[k], "tau_mem"), marker=m, color=c, label=lbl)
    a.axhline(float(two["tau_mem"]), ls="--", lw=1.2, color="0.3")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel(r"barrier ratio $U_L/U_R$"); a.set_ylabel(r"memory lifetime ($t_0$)")
    title(a, "C", "Lifetime of the memory state")
    a = axes[3]
    for k, (c, m, lbl) in sty.items():
        a.plot(num(rule[k], "ratio"), num(rule[k], "lam1"), marker=m, color=c, ls=":", ms=3)
        a.plot(num(rule[k], "ratio"), num(rule[k], "lam2"), marker=m, color=c, ms=3)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel(r"barrier ratio $U_L/U_R$"); a.set_ylabel(r"amplitude $\lambda b/k_BT$")
    a.plot([], [], color="0.4", ls=":", label=r"first pulse $\lambda_1$")
    a.plot([], [], color="0.4", label=r"second pulse $\lambda_2$")
    a.legend(loc="upper left")
    title(a, "D", "Pulse amplitudes")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.03), handlelength=1.8,
               columnspacing=1.2)
    save(fig, "fig5_three_state_staged")


# ---------------------------------------------------------------- Fig. 6 (shapes)
LABEL = {"linear": "linear ramp", "constant": "constant", "triangular": "triangular",
         "jump_crawl": "jump-crawl-jump", "s_curve": "S-curve"}
ORDER = ["linear", "constant", "s_curve", "jump_crawl", "triangular"]
MARK = {"linear": "o", "constant": "v", "triangular": "D", "jump_crawl": "s", "s_curve": "^"}

def g(shape, s):
    if shape == "linear":
        return s.copy()
    if shape == "constant":
        y = np.ones_like(s); y[0] = 0; return y
    if shape == "triangular":
        return np.where(s <= 0.5, 2 * s, 2 * (1 - s))
    if shape == "jump_crawl":
        y = 0.25 + 0.5 * s; y[0] = 0; y[-1] = 1; return y
    return np.where(s <= 0.5, 2 * s * s, 1 - 2 * (1 - s) ** 2)

def fig_shapes():
    d = rows("exp6_protocol_isosuccess.csv") + rows("exp6_protocol_isosuccess_long.csv")
    b = 5 ** 0.25; t0 = b * b
    rel = 1.0 / 3.0
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 2.55), gridspec_kw={"wspace": 0.42})
    a = axes[0]
    s = np.linspace(0, 1, 401); sr = np.linspace(1, 1 + rel, 60)
    for i, sh in enumerate(ORDER):
        y = g(sh, s)
        a.plot(s, y, color=COL[i])
        a.plot(sr, np.linspace(float(y[-1]), 0, sr.size), color=COL[i], ls="--", lw=1.1)
    a.axvline(1, color="0.5", ls=":", lw=1.0)
    a.text(1 + rel / 2, 1.04, "release", ha="center", va="bottom", fontsize=7.5, color="0.3",
           bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    a.set_xlim(0, 1 + rel); a.set_ylim(-0.03, 1.12)
    a.set_xticks([0, 0.5, 1]); a.set_xlabel(r"time $t/\tau$"); a.set_ylabel(r"$\lambda/\lambda_{\max}$")
    title(a, "A", "Schedules")
    handles = []
    for i, sh in enumerate(ORDER):
        sub = sorted([r for r in d if r["shape"] == sh and abs(float(r["target_error"])) <= 0.01],
                     key=lambda r: float(r["tau"]))
        x = num(sub, "tau") / t0
        h = axes[1].errorbar(x, num(sub, "Q_mean"), yerr=num(sub, "Q_mean_sd"), marker=MARK[sh],
                             ms=3.5, capsize=1.5, color=COL[i], label=LABEL[sh])
        axes[2].plot(x, num(sub, "lam_star") * b, marker=MARK[sh], ms=3.5, color=COL[i])
        handles.append(h)
    tesc = fp.escape_time(5.0)
    for a in axes[1:]:
        a.set_xscale("log"); a.set_xlabel(r"duration $\tau/t_0$")
        a.set_xticks([2, 10, 100]); a.set_xticklabels(["2", "10", "100"])
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.axvline(tesc, color="0.45", ls="-.", lw=1.0)
    ytop = axes[1].get_ylim()[1]
    axes[1].text(tesc * 1.1, ytop * 0.97, r"$\tau_{\rm esc}$", rotation=90, va="top", ha="left", color="0.3")
    axes[1].set_ylabel(r"heat $\langle Q\rangle/k_BT$"); title(axes[1], "B", "Heat")
    axes[2].set_ylabel(r"control $\lambda^*b/k_BT$"); title(axes[2], "C", "Control needed")
    fig.legend(handles, [LABEL[s] for s in ORDER], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, -0.02), handlelength=1.8, columnspacing=1.2)
    save(fig, "fig6_protocol_shapes")


# ---------------------------------------------------------------- Fig. 7 (energy scales)
def fig_energy():
    d = rows("feasibility_ladder.csv")
    names = {
        "Landauer bound, 1 bit": "Landauer bound, 1 bit",
        "Generalized Landauer floor, p=0.90": r"ideal reference, $p=0.90$",
        "Simulated heat, 90% overwrite (model)": r"model heat, 90% overwrite",
        "One ATP hydrolysis": "one ATP hydrolysis",
        "Electronic memory write, low": "electronic write, low",
        "Electronic memory write, high": "electronic write, high",
        "Persistent rewrite, per synapse": "persistent rewrite / synapse",
        "Action potential, older Na+ model": "action potential",
        "Integrated rewrite load, per neuron/hr": "rewrite load / neuron / h",
        "Cortical signaling, per neuron per second": "signaling / neuron / s",
        "Integrated signaling, per neuron/hr": "signaling / neuron / h",
    }
    keep = sorted([r for r in d if r["quantity"] in names], key=lambda r: float(r["energy_J"]))
    assert len(keep) == len(names)
    e = num(keep, "energy_J"); y = np.arange(len(keep))
    fig, ax = plt.subplots(figsize=(W_FIG6, 3.2))
    fig.subplots_adjust(left=0.43, right=0.97, bottom=0.14, top=0.98)
    ax.hlines(y, 1e-22, e, color="0.8", lw=1.5)
    ax.plot(e, y, "o", color=COL[0], ms=5)
    for yi, val in zip(y, e):
        ax.text(val * 2.2, yi, f"{val:.1e}", va="center", fontsize=7.5)
    ax.set_xscale("log"); ax.set_xlim(1e-22, 1e-4)
    ax.set_yticks(y); ax.set_yticklabels([names[r["quantity"]] for r in keep])
    ax.set_xlabel("energy (J)"); ax.grid(axis="y", visible=False)
    save(fig, "unused_energy_ladder")


if __name__ == "__main__":
    fig1()          # first: importing the engine overwrites rcParams
    style()
    fig2(); b_mem = fig3(); fig_barrier_control(); fig_three_state(); fig_shapes()
    print("figures written; tau_esc = release ramp at dU =", round(b_mem, 2))
