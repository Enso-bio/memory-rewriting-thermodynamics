"""Parameter-free estimate of the cost of a tilt-only write (V18).

Write from the left well to p in U = alpha (x^2-1)^2 - lambda x  (b = mu = kT = 1, time in t0).
Assumptions (valid when tau >> tau_well):
  * slow changes of lambda keep each well in local equilibrium, so they cost the reversible
    free-energy change of the occupied well;
  * the transfer over the barrier at tilt lambda dissipates the free-energy difference
    dF(lambda) = F_L(lambda) - F_R(lambda);
  * the transfer needs  tau_esc(lambda) = tau / ln(1/(1-p)),  tau_esc(lambda) = mean first-passage
    time from the left to the right minimum at fixed tilt.  Since dF grows with lambda, the cheapest
    single tilt is the smallest one that satisfies this condition: lambda*.
Because the potential is symmetric at lambda = 0, the reversible parts cancel and
    W_tilt ~ p dF(lambda*).
For alpha -> infinity, lambda* -> lambda_c and dF(lambda_c) = U(-1/sqrt3) - U(2/sqrt3) = 3 alpha:
W_tilt -> 3 p Delta U, i.e. 3 p ln10 = 6.2 kT per decade of escape time.

Usage: python code/tilt_theory.py   ->  data/tilt_theory.csv
"""
import os, sys, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
from fp_solver import escape_time

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
X = np.linspace(-2.4, 2.4, 9601)
DX = X[1] - X[0]
P_TARGET = 0.9


def lam_c(a):
    return 8 * a / (3 * np.sqrt(3))


def stationary(a, lam):
    r = np.roots([4 * a, 0, -4 * a, -lam])
    return np.sort(r[np.abs(r.imag) < 1e-9].real)        # x_L, x_B, x_R below lambda_c


def mfpt(a, lam):
    u = a * (X ** 2 - 1) ** 2 - lam * X
    xL, _, xR = stationary(a, lam)
    i0, i1 = np.searchsorted(X, xL), np.searchsorted(X, xR)
    inner = np.cumsum(np.exp(-(u - u.min()))) * DX
    return float(np.sum(np.exp(u[i0:i1] - u.min()) * inner[i0:i1]) * DX)


def dF(a, lam):
    u = a * (X ** 2 - 1) ** 2 - lam * X
    xB = stationary(a, lam)[1]
    z = lambda m: np.sum(np.exp(-(u[m] - u.min()))) * DX
    return float(np.log(z(X >= xB)) - np.log(z(X < xB)))   # F_L - F_R


def estimate(a, tau, p=P_TARGET, p0=0.0):
    """Return (lambda*, W estimate) for a write from target occupation p0 to p;
    None if even lambda -> lambda_c is too slow (fast regime) or there is no memory.

    A fraction (p - p0)/(1 - p0) of the trajectories that start outside the target must cross,
    which needs tau_esc(lambda*) = tau / ln[(1 - p0)/(1 - p)]; each crossing dissipates dF."""
    need = tau / np.log((1 - p0) / (1 - p))
    hi = lam_c(a) * (1 - 1e-4)
    g = lambda l: mfpt(a, l) - need
    if g(hi) > 0 or g(1e-6) < 0:          # fast regime, or no memory on the time scale of the write
        return None
    lam = brentq(g, 1e-6, hi, xtol=1e-6)
    return lam, (p - p0) * dF(a, lam)


if __name__ == "__main__":
    rows = []
    for a in np.round(np.linspace(1.0, 20.0, 77), 4):
        e = estimate(a, 12.0)
        if e:
            rows.append({"scan": "barrier", "a_f": a, "tau": 12.0, "tau_esc": escape_time(a),
                         "lam_star": e[0], "lam_ratio": e[0] / lam_c(a), "W_theory": e[1]})
    for a in np.round(np.linspace(1.0, 20.0, 77), 4):          # faster write of Fig. 3
        e = estimate(a, 2.0)
        if e:
            rows.append({"scan": "barrier2", "a_f": a, "tau": 2.0, "tau_esc": escape_time(a),
                         "lam_star": e[0], "lam_ratio": e[0] / lam_c(a), "W_theory": e[1]})
    for a in np.round(np.linspace(1.0, 20.0, 77), 4):          # mixed start (overwrite), tau = 12
        e = estimate(a, 12.0, p0=0.5)
        if e:
            rows.append({"scan": "mixed12", "a_f": a, "tau": 12.0, "tau_esc": escape_time(a),
                         "lam_star": e[0], "lam_ratio": e[0] / lam_c(a), "W_theory": e[1]})
    for pt in np.linspace(0.55, 0.995, 40):                     # reliability, Delta U = 8, tau = 12
        e = estimate(8.0, 12.0, p=float(pt))
        if e:
            rows.append({"scan": "reliab", "a_f": 8.0, "tau": 12.0, "tau_esc": escape_time(8.0),
                         "lam_star": e[0], "lam_ratio": float(pt), "W_theory": e[1]})
    for tau in np.geomspace(0.3, 200, 60):
        e = estimate(8.0, tau)
        if e:
            rows.append({"scan": "duration", "a_f": 8.0, "tau": tau, "tau_esc": escape_time(8.0),
                         "lam_star": e[0], "lam_ratio": e[0] / lam_c(8.0), "W_theory": e[1]})
    # the points of the optimized protocols (tilt_only_opt.py)
    for a, tau in [(5.409090909090909, 12.0), (9.090909090909092, 12.0), (14.0, 12.0),
                   (8.0, 0.5), (8.0, 1.6572270086699934), (8.0, 33.14454017339986)]:
        e = estimate(a, tau)
        rows.append({"scan": "points", "a_f": a, "tau": tau, "tau_esc": escape_time(a),
                     "lam_star": e[0] if e else "", "lam_ratio": e[0] / lam_c(a) if e else "",
                     "W_theory": e[1] if e else ""})
    # exact large-barrier limit check: dF(lambda_c) / alpha -> 3 at low temperature
    for a in (50.0, 200.0):
        rows.append({"scan": "limit", "a_f": a, "tau": "", "tau_esc": "", "lam_star": lam_c(a),
                     "lam_ratio": 1.0, "W_theory": dF(a, lam_c(a) * (1 - 1e-6)) / a})
    with open(os.path.join(DATA, "tilt_theory.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["scan"] in ("points", "limit"):
            print(r)
    # shortest tau for which the estimate applies at alpha = 8
    tmin = np.log(10) * mfpt(8.0, lam_c(8.0) * (1 - 1e-4))
    print("tau_min(alpha=8) =", tmin)
