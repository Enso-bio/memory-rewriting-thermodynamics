"""Optimise the barrier-lowering protocol over more than one parameter.

The protocol of Fig. 4A has four equal phases and one free parameter, a_low.  Here the
three phase boundaries, a_low and an early start of the tilt are all free:

    barrier  a_f -> a_low (phase 1) | a_low (phase 2) | a_low -> a_f (phase 3) | a_f (phase 4)
    tilt     0 -> s*lam   (phase 1) | -> lam          | lam                    | lam -> 0

with phase fractions f1..f4 (sum 1) and 0 <= s <= 1; lam is calibrated to p = 0.90.  The search
(Nelder-Mead from the equal-phase optimum) uses a coarser grid; the result is re-evaluated on the
grid of barrier_control.py.  The objective is the work W (see obj below).  Usage:  python code/barrier_control_opt.py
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


def unpack(x, a_f):
    e = np.exp(np.concatenate([x[:3], [0.0]]))
    f = e / e.sum()
    a_low = float(np.clip(np.exp(x[3]), bc.A_LOW_MIN, a_f))
    s = float(1 / (1 + np.exp(-x[4])))
    return f, a_low, s


def schedule(x, a_f, lam):
    f, a_low, s = unpack(x, a_f)
    t = np.concatenate([[0], np.cumsum(f)])
    return t, [[a_f, 0], [a_low, s * lam], [a_low, lam], [a_f, lam], [a_f, 0]]


def run(x, a_f, lam, tau, grid, dt):
    t, v = schedule(x, a_f, lam)
    phis = [(grid.w ** 2 - 1) ** 2, -grid.w]
    P0 = fp.equilibrium(grid, a_f * phis[0], "left")
    return fp.propagate(grid, phis, fp.piecewise(t * tau, v), tau, dt, P0)


def calibrate(x, a_f, tau, grid, dt, guess=4.0):
    f = lambda lam: run(x, a_f, lam, tau, grid, dt)["p_right"] - bc.TARGET
    hi = max(guess * 1.5, 1.0)
    while f(hi) < 0:
        hi *= 2
        if hi > 2000:
            return None, None
    lo = 0.0 if f(0.0) < 0 else None
    if lo is None:
        return None, None
    lam = brentq(f, lo, hi, xtol=1e-5, rtol=1e-8)
    return lam, run(x, a_f, lam, tau, grid, dt)


def task(args):
    a_f, tau, a_low0 = args
    t0 = time.time()
    dt_c = min(0.004, tau / 2000.0)
    x0 = np.array([0.0, 0.0, 0.0, np.log(a_low0), -6.0])
    state = {"lam": 4.0}
    def obj(x):
        lam, r = calibrate(x, a_f, tau, COARSE, dt_c, state["lam"])
        if r is None:
            return 1e6
        state["lam"] = lam
        # Minimise the work, not the heat at the end of the protocol: a protocol that raises the
        # barrier abruptly can end with energy stored in an unrelaxed distribution, which is
        # dissipated afterwards.  Left-well and 90/10 equilibrium states have the same mean
        # energy, so W is the total heat once the written state has relaxed.
        return r["W"]
    simplex = [x0] + [x0 + d for d in (np.array([.6, 0, 0, 0, 0]), np.array([0, .6, 0, 0, 0]),
                                        np.array([0, 0, .6, 0, 0]), np.array([0, 0, 0, .4, 0]),
                                        np.array([0, 0, 0, 0, 5.0]))]
    res = minimize(obj, x0, method="Nelder-Mead",
                   options={"initial_simplex": np.array(simplex), "maxfev": 160, "xatol": 0.02, "fatol": 0.002})
    out = {}
    for name, x in (("equal", x0), ("opt", res.x)):
        lam, r = calibrate(x, a_f, tau, bc.GRID, bc.dt_for(tau))
        f, a_low, s = unpack(x, a_f)
        out[name] = {"a_f": a_f, "tau": tau, "protocol": name, "f1": f[0], "f2": f[1], "f3": f[2], "f4": f[3],
                     "a_low": a_low, "s": s, "lam": lam, "p": r["p_right"], "Q": r["Q"], "W": r["W"],
                     "evals": res.nfev, "seconds": round(time.time() - t0, 1)}
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["opt"].items()},
          "equal Q", round(out["equal"]["Q"], 4), flush=True)
    return [out["equal"], out["opt"]]


def best_a_low(name, a_f, tau):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        rr = [r for r in csv.DictReader(f) if r["family"] == "labile"]
    r = min(rr, key=lambda r: abs(float(r["a_f"]) - a_f) + abs(np.log(float(r["tau"]) / tau)))
    return float(r["a_low"])


if __name__ == "__main__":
    a_grid = np.linspace(0.5, 14.0, 12)
    taus = np.geomspace(0.5, 200.0, 11)
    pts = [(float(a_grid[k]), 12.0, "barrier_control_vs_barrier.csv") for k in (4, 7, 11)] + \
          [(8.0, float(taus[k]), "barrier_control_vs_duration.csv") for k in (0, 2, 7)]
    jobs = [(a, t, best_a_low(n, a, t)) for a, t, n in pts]
    with Pool(len(jobs)) as pool:
        res = pool.map(task, jobs, chunksize=1)
    rows = [r for pair in res for r in pair]
    with open(os.path.join(DATA, "barrier_control_opt.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("done", flush=True)
