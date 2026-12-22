"""Fokker-Planck solver for an overdamped coordinate in a controlled potential.

    d rho/dt = d/dw [ (dU/dw) rho + d rho/dw ]         (mu = kT = 1, so time is in t0 for b = 1)

The potential is linear in the controls:  U(w,t) = sum_j c_j(t) phi_j(w).
Space: finite volumes with Scharfetter-Gummel fluxes (the generator satisfies detailed
balance for any fixed controls).  Time: BDF2 after one backward-Euler step.
Work is accumulated with the trapezoid rule, dW = sum_j <phi_j> dc_j, which is exact
for piecewise-linear controls up to the time-stepping error of rho.
"""
import numpy as np
from scipy.linalg import solve_banded


def bern(z):
    """Bernoulli function z/(exp(z)-1), safe near z = 0."""
    small = np.abs(z) < 1e-6
    zs = np.where(small, 1.0, z)
    return np.where(small, 1.0 - 0.5 * z, zs / np.expm1(zs))


class Grid:
    def __init__(self, L, dx):
        n = int(round(L / dx))
        self.dx = dx
        self.w = (np.arange(-n, n) + 0.5) * dx          # cell centres; a face sits at w = 0
        self.right = self.w > 0


def equilibrium(grid, U, side=None):
    """Boltzmann cell probabilities of U; side = 'left'/'right' restricts to one well."""
    p = np.exp(-(U - U.min()))
    if side == "left":
        p = np.where(grid.right, 0.0, p)
    elif side == "right":
        p = np.where(grid.right, p, 0.0)
    return p / p.sum()


def propagate(grid, phis, c_of_t, T, dt, P0):
    """Evolve cell probabilities P under controls c_of_t(t) -> array of len(phis).

    Returns dict with final P, work W, heat Q = W - dE, p_right, and per-control work.
    """
    phis = np.asarray(phis)
    dphi = np.diff(phis, axis=1)                         # (n_controls, n_cells-1)
    n = max(4, int(round(T / dt)))
    dt = T / n
    inv = 1.0 / grid.dx ** 2
    N = grid.w.size
    ab = np.zeros((3, N))

    def solve(c, rhs, lead, h):
        z = c @ dphi
        kp, km = bern(z) * inv, bern(-z) * inv           # i -> i+1 and i+1 -> i rates
        diag = np.full(N, lead)
        diag[:-1] += h * kp
        diag[1:] += h * km
        ab[0, 1:] = -h * km
        ab[1, :] = diag
        ab[2, :-1] = -h * kp
        return solve_banded((1, 1), ab, rhs, check_finite=False)

    c_prev = np.asarray(c_of_t(0.0), dtype=float)
    P_prev, P = None, P0.copy()
    f_prev = phis @ P
    E0 = float(c_prev @ f_prev)
    Wj = np.zeros(len(phis))
    for k in range(1, n + 1):
        c = np.asarray(c_of_t(k * dt), dtype=float)
        if P_prev is None:
            P_new = solve(c, P, 1.0, dt)                                  # backward Euler
        else:
            P_new = solve(c, 4.0 * P - P_prev, 3.0, 2.0 * dt)             # BDF2
        f = phis @ P_new
        Wj += 0.5 * (f + f_prev) * (c - c_prev)
        P_prev, P, f_prev, c_prev = P, P_new, f, c
    W = float(Wj.sum())
    dE = float(c_prev @ f_prev) - E0
    return {"P": P, "W": W, "Q": W - dE, "dE": dE, "p_right": float(P[grid.right].sum()),
            "W_controls": Wj, "mass": float(P.sum())}


def piecewise(times, values):
    """Piecewise-linear control schedule through (times[k], values[k]); values[k] is a vector."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    def c(t):
        return np.array([np.interp(t, times, values[:, j]) for j in range(values.shape[1])])
    return c


def escape_time(a, b=1.0):
    """Zero-control mean first-passage time from the left to the right minimum (mu = kT = 1)."""
    U = lambda w: a * (w * w - b * b) ** 2
    lim = np.sqrt(b * b + np.sqrt(60.0 / a))
    z = np.linspace(-lim, b, 400001)
    boltz = np.exp(-U(z))
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (boltz[1:] + boltz[:-1]) * np.diff(z))])
    y = np.linspace(-b, b, 80001)
    return float(np.trapezoid(np.exp(U(y)) * np.interp(y, z, cum), y))
