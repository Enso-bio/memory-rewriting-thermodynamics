"""Reference bounds for the tilt-only writes (no stochastic simulation).

1. Finite-time bounds for the overwrite of Fig. 2 (equal mixture -> p = 0.90):
   - full control, final state in local equilibrium:  Q >= Q_ref(p) + W2^2/tau   (Aurell et al. 2011;
     Proesmans et al. 2020), W2 = Wasserstein distance between initial and final distributions;
   - full control, any final distribution with P(w>0) = p:  Q >= Q_ref(p) + C/tau, where C moves the
     misplaced probability only to the boundary w = 0 (Proesmans et al. 2020).
2. Time-symmetric bound of Riechers et al. (2020) for the triangular pulse, which is time-symmetric:
   W >= sum_m mu0(m) sum_m' p(m->m') ln[ p(m->m') / p(m'->m) ].
   The transition probabilities are computed with the Fokker-Planck solver at the calibrated tilt.
"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
import fp_solver as fp

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
P = 0.90
QREF = np.log(2) + P * np.log(P) + (1 - P) * np.log(1 - P)

def transport_coefficients(a):
    w = np.linspace(-4, 4, 400001); dw = w[1] - w[0]
    p0 = np.exp(-a * (w * w - 1) ** 2); p0 /= p0.sum() * dw
    pt = np.where(w < 0, 2 * (1 - P), 2 * P) * p0
    F0, Ft = np.cumsum(p0) * dw, np.cumsum(pt) * dw
    y = np.linspace(1e-6, 1 - 1e-6, 400001)
    w2 = np.trapezoid((np.interp(y, F0, w) - np.interp(y, Ft, w)) ** 2, y)
    # nearest (P - 1/2) of probability on the wrong side, moved to w = 0
    left = w < 0
    cum_from_zero = np.cumsum((p0[left] * dw)[::-1])
    k = np.searchsorted(cum_from_zero, P - 0.5)
    c_edge = np.sum((p0[left] * w[left] ** 2 * dw)[::-1][:k])
    return float(w2), float(c_edge)

def tri_run(a, lam, tau, side, L=4.0, dx=0.01):
    g = fp.Grid(L, dx)
    phis = [a * (g.w ** 2 - 1) ** 2, -g.w]
    P0 = fp.equilibrium(g, phis[0], side)
    c = fp.piecewise([0, tau / 2, tau], [[1, 0], [1, lam], [1, 0]])
    return fp.propagate(g, phis, c, tau, min(0.002, tau / 4000), P0)

def riechers(a, tau, start):
    """start = 'left' (known-state write) or None (equal mixture)."""
    f = lambda lam: tri_run(a, lam, tau, start)["p_right"] - P
    hi = 4.0
    while f(hi) < 0: hi *= 2
    lam = brentq(f, 0, hi, xtol=1e-6)
    r = tri_run(a, lam, tau, start)
    pLR = tri_run(a, lam, tau, "left")["p_right"]
    pRL = max(1.0 - tri_run(a, lam, tau, "right")["p_right"], 1e-300)
    if start == "left":
        bound = pLR * np.log(pLR / pRL) + (1 - pLR) * 0.0
    else:
        bound = 0.5 * (pLR - pRL) * np.log(pLR / pRL)
    return {"a": a, "tau": tau, "start": start or "mix", "lam": lam, "W": r["W"], "Q": r["Q"],
            "p_LR": pLR, "p_RL": pRL, "W_tsym_bound": float(bound), "tau_esc": fp.escape_time(a)}

if __name__ == "__main__":
    rows = []
    for a in (1.5, 6.0):
        w2, ce = transport_coefficients(a)
        rows.append({"a": a, "Q_ref": QREF, "W2sq_local_eq": w2, "C_edge": ce})
        print(f"a={a}: Q_ref={QREF:.4f}  W2^2(local eq.)={w2:.4f}  C_edge={ce:.4f}")
    with open(os.path.join(DATA, "finite_time_bounds.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

    out = []
    print("Riechers bound, known-state write, tau = 12 (Fig. 3)")
    for a in np.linspace(0.5, 14.0, 12):
        r = riechers(float(a), 12.0, "left"); out.append(r)
        print(f"  a={a:5.2f} lam={r['lam']:6.3f} W={r['W']:6.3f} p_RL={r['p_RL']:.3e} bound={r['W_tsym_bound']:6.3f}")
    print("Riechers bound, overwrite from mixture, a = 1.5 (Fig. 2)")
    for tau in (0.1, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0):
        r = riechers(1.5, tau, None); out.append(r)
        print(f"  tau={tau:5.1f} lam={r['lam']:7.3f} W={r['W']:6.3f} p_LR={r['p_LR']:.3f} p_RL={r['p_RL']:.3e} bound={r['W_tsym_bound']:6.3f}")
    with open(os.path.join(DATA, "time_symmetric_bound.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
