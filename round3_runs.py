"""Simulations requested in Mark's comments on V18 (Fokker-Planck solver).

  grey15     mixed-start overwrite, triangular pulse, Delta U = 15 kT (ten times the main barrier),
             same durations as the Delta U = 6 kT curve of Fig. 2B; plus a check at Delta U = 6 kT
             against the Euler-Maruyama values of exp1b_target_summary_a6.csv
  fast       known-state write, triangular pulse of 2 t0, over the barrier grid of Fig. 3
  mixed      triangular pulse of 12 t0 from a mixed (two-well equilibrium) start, same barriers
  reliab     heat against the target reliability at Delta U = 8 kT, tau = 12 t0, for the triangular
             pulse, the ramp with fast release and the barrier-lowering protocol

Usage: python code/round3_runs.py   ->  data/round3_*.csv
"""
import os, sys, csv, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from multiprocessing import Pool
import fp_solver as fp
from barrier_control import GRID, PHIS, schedule, dt_for, A_LOW_MIN

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def run(family, a_f, lam, tau, a_low=None, start="left"):
    P0 = fp.equilibrium(GRID, a_f * PHIS[0], None if start == "mix" else start)
    return fp.propagate(GRID, PHIS, schedule(family, a_f, lam, tau, a_low), tau, dt_for(tau), P0)


def calibrate(family, a_f, tau, a_low=None, start="left", target=0.9):
    f = lambda lam: run(family, a_f, lam, tau, a_low, start)["p_right"] - target
    hi = 4.0
    while f(hi) < 0:
        hi *= 2
        if hi > 40000:
            return None
    lam = brentq(f, 0.0, hi, xtol=1e-5, rtol=1e-8)
    r = run(family, a_f, lam, tau, a_low, start)
    return {"family": family, "a_f": a_f, "tau": tau, "a_low": a_low if a_low is not None else a_f,
            "start": start, "target": target, "lam": lam, "p": r["p_right"], "Q": r["Q"], "W": r["W"]}


def best_labile(a_f, tau, target):
    cache = []
    def obj(x):
        r = calibrate("labile", a_f, tau, float(np.exp(x)), target=target)
        if r:
            cache.append(r)
        return r["Q"] if r else 1e9
    xs = np.linspace(np.log(A_LOW_MIN), np.log(a_f), 9)
    qs = [obj(x) for x in xs]
    k = int(np.argmin(qs))
    minimize_scalar(obj, bounds=(xs[max(0, k - 1)], xs[min(8, k + 1)]), method="bounded",
                    options={"xatol": 0.02})
    return min(cache, key=lambda r: r["Q"])


def task(job):
    scan, fam, a_f, tau, start, target = job
    t = time.time()
    r = best_labile(a_f, tau, target) if fam == "labile" else calibrate(fam, a_f, tau, start=start, target=target)
    r = r or {"family": fam, "a_f": a_f, "tau": tau, "start": start, "target": target}
    r.update({"scan": scan, "tau_esc": fp.escape_time(a_f), "seconds": round(time.time() - t, 1)})
    print(scan, fam, round(a_f, 2), round(tau, 3), target, round(r.get("Q", float("nan")), 3), flush=True)
    return r


if __name__ == "__main__":
    grid = [float(a) for a in np.linspace(0.5, 14.0, 12)]
    jobs = [("grey15", "tri", 15.0, t, "mix", 0.9) for t in (0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 5.0, 10.0)]
    jobs += [("check6", "tri", 6.0, t, "mix", 0.9) for t in (0.1, 1.0, 10.0)]
    jobs += [("fast", "tri", a, 2.0, "left", 0.9) for a in grid]
    jobs += [("mixed", "tri", a, 12.0, "mix", 0.9) for a in grid]
    jobs += [("reliab", f, 8.0, 12.0, "left", p) for f in ("labile", "tri", "ramp_0.1")
             for p in (0.6, 0.7, 0.8, 0.9, 0.95, 0.99)]
    with Pool(10) as pool:
        rows = pool.map(task, jobs, chunksize=1)
    fields = ["scan", "family", "a_f", "tau", "tau_esc", "start", "target", "a_low", "lam", "p", "Q", "W", "seconds"]
    with open(os.path.join(DATA, "round3_runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
