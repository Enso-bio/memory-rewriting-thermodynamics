"""Three-state staged write compared with the two-state write under two matching rules.

  passage    (as in V15)  the zero-control left-to-right passage time equals tau_esc of the
                          two-state reference (Delta U = 5 kT)
  retention  (new)        the lifetime of the memory state, the mean first-passage time from the
                          right minimum to the middle minimum, equals tau_esc of the reference

Both systems are read out at the top of the barrier that guards the memory state (w > 0 for
two states, w > 0.5 for three states) and both start from their own equilibrium distribution.
For each system the excess is measured against its own reference: for a write that starts in
equilibrium and returns to the same potential, W >= W_ref = kT [p ln(p/q) + (1-p) ln((1-p)/(1-q))],
q = equilibrium occupation of the target; the corresponding heat reference is Q_ref = W_ref - dE*,
with dE* the energy change to the final state that is in equilibrium within the target and within
its complement.  For the symmetric two-state potential, W_ref = Q_ref = Q_ref(p) of Eq. (8).

Same potential, pulses (two triangular pulses of 10 t0), target p = 0.90 and lambda search as
three_state_v15.py, but with the vectorised Fokker-Planck solver of fp_solver.py.
Usage:  python code/three_state_matched.py
"""
import sys, os, csv, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq, bisect, minimize_scalar
from multiprocessing import Pool
import fp_solver as fp

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
TARGET, TAU, KWALL = 0.90, 20.0, 50.0
LEFT, RIGHT = -2.5, 5.0
COARSE, FINE = (0.01, 0.005), (0.005, 0.00125)


class Grid:
    def __init__(self, dx, thr):
        n = int(round((RIGHT - LEFT) / dx))
        self.dx = dx
        self.w = LEFT + (np.arange(n) + 0.5) * dx          # a cell face sits at the readout threshold
        self.right = self.w > thr


def u2(w):
    return 5.0 * (w * w - 1) ** 2


def u3(w, ul, ur):
    return np.where(w < -1, KWALL * (w + 1) ** 2,
           np.where(w < 0, 16 * ul * w * w * (w + 1) ** 2,
           np.where(w <= 1, 16 * ur * w * w * (w - 1) ** 2, KWALL * (w - 1) ** 2)))


def mfpt(U, x_from, x_to):
    """Mean first-passage time between two minima, x_from < x_to or x_from > x_to (mu = kT = 1)."""
    z = np.linspace(-3.5, 4.0, 300001); h = z[1] - z[0]
    v = U(z); v = np.clip(v - v.min(), None, 600)
    if x_from < x_to:                                    # inner integral from -inf to y
        inner = np.cumsum(np.exp(-v)) * h
        m = (z >= x_from) & (z <= x_to)
    else:                                                # inner integral from y to +inf
        inner = np.cumsum(np.exp(-v)[::-1])[::-1] * h
        m = (z >= x_to) & (z <= x_from)
    return float(np.trapezoid((np.exp(v) * inner)[m], z[m]))


def system(staged, ul=0.0, ur=0.0, dx=COARSE[0]):
    g = Grid(dx, 0.5 if staged else 0.0)
    U = u3(g.w, ul, ur) if staged else u2(g.w)
    P0 = np.where(np.abs(g.w) <= 2, np.exp(-(U - U.min())), 0.0); P0 /= P0.sum()
    return g, U, P0


def schedule(staged, l1, l2):
    if staged:
        return fp.piecewise([0, 5, 10, 15, 20], [[1, 0], [1, l1], [1, 0], [1, l2], [1, 0]])
    return fp.piecewise([0, 10, 20], [[1, 0], [1, l1], [1, 0]])


def evaluate(staged, ul, ur, l1, l2, res):
    dx, dt = res
    g, U, P0 = system(staged, ul, ur, dx)
    return fp.propagate(g, [U, -g.w], schedule(staged, l1, l2), TAU, dt, P0)


def references(staged, ul, ur):
    g, U, P0 = system(staged, ul, ur, FINE[0])
    q = float(P0[g.right].sum()); p = TARGET
    w_ref = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    Pf = np.where(g.right, p * P0 / q, (1 - p) * P0 / (1 - q))
    dE = float(Pf @ U - P0 @ U)
    return q, float(w_ref), float(w_ref - dE)


def tune_l2(staged, ul, ur, l1, res):
    f = lambda l2: evaluate(staged, ul, ur, l1, l2, res)["p_right"] - TARGET
    if f(0.0) > 0 or f(280.0) < 0:
        return None
    l2 = brentq(f, 0.0, 280.0, xtol=1e-5, rtol=1e-8)
    return l2, evaluate(staged, ul, ur, l1, l2, res)


def search(ul, ur):
    cache = {}
    def obj(l1):
        key = round(float(l1), 6)
        if key not in cache:
            cache[key] = tune_l2(True, ul, ur, key, COARSE)
        return cache[key][1]["Q"] if cache[key] else 1e6
    grid = np.array([0, .5, 1, 2, 3, 4, 6, 8, 12, 20, 32.])
    sc = [obj(x) for x in grid]; i = int(np.argmin(sc))
    opt = minimize_scalar(obj, bounds=(grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]),
                          method="bounded", options={"xatol": .025})
    l1 = float(opt.x) if opt.fun < sc[i] else float(grid[i])
    best = None
    for l in sorted({l1, max(0.0, l1 - .1), l1 + .1}):
        t = tune_l2(True, ul, ur, l, FINE)
        if t and (best is None or t[1]["Q"] < best[2]["Q"]):
            best = (l, t[0], t[1])
    return best


TAU_REF = None


def job(args):
    rule, ratio = args
    t0 = time.time()
    target = mfpt(u2, -1.0, 1.0)
    if rule == "passage":
        f = lambda x: mfpt(lambda w: u3(w, ratio * x, x), -1.0, 1.0) - target
    else:
        f = lambda x: mfpt(lambda w: u3(w, ratio * x, x), 1.0, 0.0) - target
    ur = bisect(f, 0.01, 50, xtol=1e-8); ul = ratio * ur
    U = lambda w: u3(w, ul, ur)
    row = {"rule": rule, "ratio": ratio, "UL": ul, "UR": ur,
           "tau_LR": mfpt(U, -1.0, 1.0), "tau_mem": mfpt(U, 1.0, 0.0)}
    q, w_ref, q_ref = references(True, ul, ur)
    row.update({"q_target": q, "W_ref": w_ref, "Q_ref": q_ref})
    best = search(ul, ur)
    if best:
        l1, l2, r = best
        chk = evaluate(True, ul, ur, l1, l2, (FINE[0] / 2, FINE[1] / 2))
        row.update({"lam1": l1, "lam2": l2, "p": r["p_right"], "W": r["W"], "Q": r["Q"],
                    "W_excess": r["W"] - w_ref, "Q_excess": r["Q"] - q_ref,
                    "dQ_grid": chk["Q"] - r["Q"], "dp_grid": chk["p_right"] - r["p_right"]})
    row["seconds"] = round(time.time() - t0, 1)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def two_state():
    f = lambda l: evaluate(False, 0, 0, l, 0, FINE)["p_right"] - TARGET
    lam = brentq(f, 0, 12, xtol=1e-6)
    r = evaluate(False, 0, 0, lam, 0, FINE)
    q, w_ref, q_ref = references(False, 0, 0)
    tau = mfpt(u2, -1.0, 1.0)
    return {"rule": "two_state", "ratio": "", "UL": "", "UR": 5.0, "tau_LR": tau, "tau_mem": tau,
            "q_target": q, "W_ref": w_ref, "Q_ref": q_ref, "lam1": lam, "lam2": "", "p": r["p_right"],
            "W": r["W"], "Q": r["Q"], "W_excess": r["W"] - w_ref, "Q_excess": r["Q"] - q_ref}


if __name__ == "__main__":
    jobs = [("passage", float(x)) for x in np.geomspace(.02, 50, 15)] + \
           [("retention", float(x)) for x in np.geomspace(.02, 5, 12)]
    with Pool(9) as pool:
        out = pool.map(job, jobs, chunksize=1)
    out = [two_state()] + out
    fields = list(dict.fromkeys(k for r in out for k in r))
    with open(os.path.join(DATA, "three_state_matched.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields); wr.writeheader(); wr.writerows(out)
    print("done", flush=True)
