"""Optimise the tilt-only protocol with the same effort as the barrier protocol.

Fair comparison for barrier_control_opt.py: the barrier stays at its resting value and the tilt
follows a free piecewise-linear profile through

    (0, 0), (t1, v1 lam), (t2, v2 lam), (t3, v3 lam), (t4, lam), (1, 0)       (times in units of tau)

with the five segment durations (softmax of four free numbers) and v1..v3 in (0, 2) free: 7 parameters.
Jumps (segments of zero length), slow ramps with fast releases and non-monotonic profiles are all
members of the family.  lam is calibrated to p = 0.90.  Nelder-Mead from two starts (ramp releasing
during 0.1 of the duration, and a jump-crawl-jump-like profile); the objective is the work W, as in
barrier_control_opt.py.  Same six (barrier, duration) points.  Usage:  python code/tilt_only_opt.py
"""
import sys, os, csv, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq, minimize
from multiprocessing import Pool
import fp_solver as fp
import barrier_control as bc

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
COARSE = fp.Grid(4.0, 0.02)


def unpack(x):
    e = np.exp(np.concatenate([x[:4], [0.0]]))
    f = e / e.sum()
    v = 2.0 / (1.0 + np.exp(-np.asarray(x[4:7])))
    return f, v


def run(x, a_f, lam, tau, grid, dt):
    f, v = unpack(x)
    t = np.concatenate([[0], np.cumsum(f)])
    vals = [[a_f, 0], [a_f, v[0] * lam], [a_f, v[1] * lam], [a_f, v[2] * lam], [a_f, lam], [a_f, 0]]
    phis = [(grid.w ** 2 - 1) ** 2, -grid.w]
    P0 = fp.equilibrium(grid, a_f * phis[0], "left")
    return fp.propagate(grid, phis, fp.piecewise(t * tau, vals), tau, dt, P0)


def calibrate(x, a_f, tau, grid, dt, guess=8.0):
    g = lambda lam: run(x, a_f, lam, tau, grid, dt)["p_right"] - bc.TARGET
    hi = max(1.5 * guess, 2.0)
    while g(hi) < 0:
        hi *= 2
        if hi > 4000:
            return None, None
    lam = brentq(g, 0.0, hi, xtol=1e-5, rtol=1e-8)
    return lam, run(x, a_f, lam, tau, grid, dt)


def logit(v):                       # inverse of 2/(1+exp(-x))
    v = np.clip(np.asarray(v) / 2.0, 1e-4, 1 - 1e-4)
    return np.log(v / (1 - v))


def start(kind):
    if kind == "ramp":              # linear rise during 0.9 tau, release during 0.1 tau
        f = np.array([0.225, 0.225, 0.225, 0.225, 0.1]); v = [0.25, 0.5, 0.75]
    else:                           # jump to 1/4, crawl to 3/4, jump to full, release in 0.05 tau
        f = np.array([0.01, 0.31, 0.31, 0.32, 0.05]); v = [0.25, 0.5, 0.75]
    return np.concatenate([np.log(f[:4] / f[4]), logit(v)])


def task(args):
    a_f, tau, kind = args
    t0 = time.time()
    dt_c = min(0.004, tau / 2000.0)
    x0 = start(kind)
    state = {"lam": 8.0}
    def obj(x):
        lam, r = calibrate(x, a_f, tau, COARSE, dt_c, state["lam"])
        if r is None:
            return 1e6
        state["lam"] = lam
        return r["W"]
    res = minimize(obj, x0, method="Nelder-Mead",
                   options={"maxfev": 260, "xatol": 0.02, "fatol": 0.002, "adaptive": True})
    out = []
    for name, x in (("start_" + kind, x0), ("opt_" + kind, res.x)):
        lam, r = calibrate(x, a_f, tau, bc.GRID, bc.dt_for(tau), state["lam"])
        f, v = unpack(x)
        out.append({"a_f": a_f, "tau": tau, "protocol": name,
                    **{f"f{k + 1}": f[k] for k in range(5)}, **{f"v{k + 1}": v[k] for k in range(3)},
                    "lam": lam, "p": r["p_right"], "Q": r["Q"], "W": r["W"],
                    "evals": res.nfev, "seconds": round(time.time() - t0, 1)})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[1].items()},
          "start W", round(out[0]["W"], 4), flush=True)
    return out


if __name__ == "__main__":
    a_grid = np.linspace(0.5, 14.0, 12)
    taus = np.geomspace(0.5, 200.0, 11)
    pts = [(float(a_grid[k]), 12.0) for k in (4, 7, 11)] + [(8.0, float(taus[k])) for k in (0, 2, 7)]
    jobs = [(a, t, kind) for a, t in pts for kind in ("ramp", "jcj")]
    with Pool(len(jobs)) as pool:
        res = pool.map(task, jobs, chunksize=1)
    rows = [r for pair in res for r in pair]
    with open(os.path.join(DATA, "tilt_only_opt.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("done", flush=True)
