"""Validate fp_solver against known results before using it."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
import fp_solver as fp

def tri(lam, T):
    return fp.piecewise([0, T / 2, T], [[1, 0], [1, lam], [1, 0]])

def run(a, lam, T, dx, dt, L=3.0, side="left"):
    g = fp.Grid(L, dx)
    phis = [a * (g.w ** 2 - 1) ** 2, -g.w]
    P0 = fp.equilibrium(g, phis[0], side)
    return fp.propagate(g, phis, tri(lam, T), T, dt, P0)

# 1. Two-state reference of the paper (a = 5, single triangular pulse of 20 t0, equilibrium start,
#    p = 0.90): lambda = 3.17655, Q = 1.79180, W = 1.79068 (data/two_state_v15.csv).
t = time.time()
r = run(5.0, 3.1765538126413766, 20.0, 0.005, 0.00125, side=None)
print(f"two-state ref: p={r['p_right']:.6f} (0.900000)  Q={r['Q']:.5f} (1.79180)  W={r['W']:.5f} (1.79068)  mass={r['mass']:.12f}  [{time.time()-t:.1f}s]")

# 2. Convergence in dx and dt for a hard case (high barrier, large tilt).
for dx, dt in [(0.01, 0.002), (0.005, 0.002), (0.01, 0.001), (0.005, 0.001), (0.0025, 0.0005)]:
    t = time.time()
    r = run(12.77, 14.93, 12.0, dx, dt)
    print(f"a=12.77 lam=14.93 dx={dx} dt={dt}: p={r['p_right']:.5f} Q={r['Q']:.4f} W={r['W']:.4f} [{time.time()-t:.1f}s]")

# 3. Barrier sweep of Fig. 3 (Euler-Maruyama, harmonic start): lam*, Q from the V15 CSV.
for a, lam_mc, q_mc in [(2.9545, 5.39, 3.70), (5.409, 4.60, 5.49), (9.0909, 9.65, 13.61), (12.7727, 14.93, 22.39)]:
    f = lambda lam: run(a, lam, 12.0, 0.01, 0.002)["p_right"] - 0.9
    lam = brentq(f, 0.5, 30, xtol=1e-4)
    r = run(a, lam, 12.0, 0.01, 0.002)
    print(f"a={a:.2f}: FP lam*={lam:.3f} Q={r['Q']:.3f}   EM (V15): lam*={lam_mc} Q={q_mc}")

# 4. Quasi-static check: very slow tilt at a low barrier returns W -> 0 and p -> 0.5.
r = run(1.5, 2.0, 2000.0, 0.02, 0.02, side=None)
print(f"slow cycle a=1.5: W={r['W']:.4f} (-> 0)  p={r['p_right']:.4f} (-> 0.5)")
