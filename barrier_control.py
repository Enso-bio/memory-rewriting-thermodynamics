"""Does lowering the barrier during the write remove the cost of persistence?

Known-state write (left well -> right well) to p = 0.90 in U = a(t)(w^2-1)^2 - lambda(t) w,
with the barrier a(t) returning to its resting value a_f at the end.  Three protocol families,
all piecewise linear, total duration tau:

  tri        tilt only, triangular pulse (the protocol of Fig. 3)
  ramp_r     tilt only, ramp up during (1-r) tau, release during r tau   (r = 0.25, 0.1, 0.05)
  labile     four equal phases: lower barrier a_f -> a_low | tilt 0 -> lam | raise barrier | release tilt
             a_low is optimized; a_low = a_f is the tilt-only member of this family ("hold").

For each protocol the tilt amplitude is calibrated to p = 0.90 with the deterministic
Fokker-Planck solver.  Usage:  python code/barrier_control.py [barrier|duration|mc]
"""
import sys, os, csv, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from multiprocessing import Pool
import fp_solver as fp

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
TARGET, L, DX = 0.90, 4.0, 0.01
A_LOW_MIN = 0.25
GRID = fp.Grid(L, DX)
PHIS = [(GRID.w ** 2 - 1) ** 2, -GRID.w]

def dt_for(tau):
    return min(0.002, tau / 4000.0) if tau <= 50 else 0.004

def schedule(family, a_f, lam, tau, a_low=None):
    if family == "tri":
        return fp.piecewise([0, tau / 2, tau], [[a_f, 0], [a_f, lam], [a_f, 0]])
    if family.startswith("ramp_"):
        r = float(family.split("_")[1])
        return fp.piecewise([0, (1 - r) * tau, tau], [[a_f, 0], [a_f, lam], [a_f, 0]])
    if family == "labile":
        q = tau / 4
        return fp.piecewise([0, q, 2 * q, 3 * q, tau],
                            [[a_f, 0], [a_low, 0], [a_low, lam], [a_f, lam], [a_f, 0]])
    raise ValueError(family)

def run(family, a_f, lam, tau, a_low=None):
    P0 = fp.equilibrium(GRID, a_f * PHIS[0], "left")
    return fp.propagate(GRID, PHIS, schedule(family, a_f, lam, tau, a_low), tau, dt_for(tau), P0)

def calibrate(family, a_f, tau, a_low=None):
    f = lambda lam: run(family, a_f, lam, tau, a_low)["p_right"] - TARGET
    hi = 4.0
    while f(hi) < 0:
        hi *= 2
        if hi > 2000:
            return None
    lam = brentq(f, 0.0, hi, xtol=1e-5, rtol=1e-8)
    r = run(family, a_f, lam, tau, a_low)
    return {"family": family, "a_f": a_f, "tau": tau, "a_low": a_low if a_low is not None else a_f,
            "lam": lam, "p": r["p_right"], "Q": r["Q"], "W": r["W"],
            "W_barrier": r["W_controls"][0], "W_tilt": r["W_controls"][1]}

def best_labile(a_f, tau):
    lo, hi = np.log(A_LOW_MIN), np.log(a_f)
    if hi <= lo + 1e-9:
        return calibrate("labile", a_f, tau, a_f)
    cache = {}
    def obj(x):
        res = calibrate("labile", a_f, tau, float(np.exp(x)))
        cache[x] = res
        return res["Q"] if res else 1e9
    # coarse scan first: the heat can have more than one local minimum in a_low
    xs = np.linspace(lo, hi, 9)
    qs = [obj(x) for x in xs]
    k = int(np.argmin(qs))
    a, b = xs[max(0, k - 1)], xs[min(len(xs) - 1, k + 1)]
    opt = minimize_scalar(obj, bounds=(a, b), method="bounded", options={"xatol": 0.02})
    best = min((v for v in cache.values() if v), key=lambda v: v["Q"])
    return best

def task(args):
    kind, a_f, tau = args
    t = time.time()
    if kind == "labile":
        res = best_labile(a_f, tau)
    elif kind == "hold":
        res = calibrate("labile", a_f, tau, a_f); res["family"] = "hold"
    else:
        res = calibrate(kind, a_f, tau)
    if res is None:
        res = {"family": kind, "a_f": a_f, "tau": tau}
    res["tau_esc"] = fp.escape_time(a_f)
    res["seconds"] = round(time.time() - t, 1)
    print(kind, f"a_f={a_f:.2f} tau={tau:.2f}", {k: (round(v, 4) if isinstance(v, float) else v)
                                                  for k, v in res.items() if k in ("a_low", "lam", "p", "Q")}, flush=True)
    return res

FIELDS = ["family", "a_f", "tau", "tau_esc", "a_low", "lam", "p", "Q", "W", "W_barrier", "W_tilt", "seconds"]
KINDS = ["tri", "ramp_0.25", "ramp_0.1", "ramp_0.05", "hold", "labile"]

def dump(name, rows):
    with open(os.path.join(DATA, name), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS); wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in FIELDS})

def mc_check(a_f, tau, a_low, lam, n=60000, dt=5e-4, seed=1):
    """Independent Euler-Maruyama evaluation of one labile protocol."""
    rng = np.random.default_rng(seed)
    wmax = np.sqrt(1 + np.sqrt(40.0 / a_f))
    g = np.linspace(-wmax, 0, 20001); pdf = np.exp(-a_f * (g * g - 1) ** 2)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]))])
    w = np.interp(rng.random(n), cdf / cdf[-1], g)
    c = schedule("labile", a_f, lam, tau, a_low)
    steps = int(round(tau / dt)); W = np.zeros(n)
    a0, l0 = c(0.0); E0 = a0 * (w * w - 1) ** 2 - l0 * w
    ca, cl = a0, l0
    for k in range(1, steps + 1):
        na, nl = c(k * dt)
        wn = w - (4 * ca * w * (w * w - 1) - cl) * dt + np.sqrt(2 * dt) * rng.standard_normal(n)
        W += 0.5 * ((w * w - 1) ** 2 + (wn * wn - 1) ** 2) * (na - ca) - 0.5 * (w + wn) * (nl - cl)
        w, ca, cl = wn, na, nl
    Q = W - (ca * (w * w - 1) ** 2 - cl * w - E0)
    return {"p_mc": float((w > 0).mean()), "p_se": float(np.sqrt(0.09 / n)),
            "Q_mc": float(Q.mean()), "Q_se": float(Q.std(ddof=1) / np.sqrt(n))}

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "barrier":
        a_grid = np.linspace(0.5, 14.0, 12)
        jobs = [(k, float(a), 12.0) for a in a_grid for k in KINDS]
        with Pool(10) as pool:
            rows = pool.map(task, jobs, chunksize=1)
        dump("barrier_control_vs_barrier.csv", rows)
    elif mode == "duration":
        taus = np.geomspace(0.5, 200.0, 11)
        jobs = [(k, 8.0, float(t)) for t in taus for k in ["tri", "ramp_0.1", "hold", "labile"]]
        with Pool(10) as pool:
            rows = pool.map(task, jobs, chunksize=1)
        dump("barrier_control_vs_duration.csv", rows)
    elif mode == "map":
        # saving from lowering the barrier, over barrier height and write duration
        taus = np.geomspace(0.5, 100.0, 10)
        jobs = [(k, a, float(t)) for a in (5.0, 6.5, 8.0, 10.0, 12.0, 14.0) for t in taus
                for k in ["tri", "ramp_0.1", "ramp_0.05", "labile"]]
        with Pool(10) as pool:
            rows = pool.map(task, jobs, chunksize=1)
        dump("barrier_control_map.csv", rows)
    elif mode == "mc":
        with open(os.path.join(DATA, "barrier_control_vs_barrier.csv"), encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["family"] == "labile"]
        out = []
        for r in rows[2::4]:
            m = mc_check(float(r["a_f"]), float(r["tau"]), float(r["a_low"]), float(r["lam"]))
            m.update({"a_f": r["a_f"], "a_low": r["a_low"], "lam": r["lam"], "p_fp": r["p"], "Q_fp": r["Q"]})
            print(m, flush=True); out.append(m)
        with open(os.path.join(DATA, "barrier_control_mc_check.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
