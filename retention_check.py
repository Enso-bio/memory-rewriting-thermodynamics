"""How long does the written state stay above a given reliability after the write?

Takes the calibrated writes of barrier_control_vs_barrier.csv (tau = 12 t0, p = 0.90), lets the
final distribution evolve at zero control, and records p(t) = P(w > 0).  For a symmetric
two-state system with minimum-to-minimum time tau_esc, p(t) ~ 1/2 + (p0 - 1/2) exp(-2 t / tau_esc),
so p falls from 0.90 to 0.80 after (ln 4/3)/2 = 0.144 tau_esc.
Usage:  python code/retention_check.py
"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fp_solver as fp
import barrier_control as bc

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def hold(P, a_f, T, n=400):
    c = fp.piecewise([0, T], [[a_f, 0], [a_f, 0]])
    ts, ps = [0.0], [float(P[bc.GRID.right].sum())]
    seg = T / n
    for k in range(n):
        r = fp.propagate(bc.GRID, bc.PHIS, c, seg, seg / 20, P)
        P = r["P"]; ts.append((k + 1) * seg); ps.append(r["p_right"])
    return np.array(ts), np.array(ps)


if __name__ == "__main__":
    with open(os.path.join(DATA, "barrier_control_vs_barrier.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["family"] in ("tri", "ramp_0.1", "labile") and r["Q"]]
    out = []
    for r in rows:
        a_f = float(r["a_f"])
        if a_f < 4.0:
            continue
        tau, lam, a_low = float(r["tau"]), float(r["lam"]), float(r["a_low"])
        P = bc.run(r["family"], a_f, lam, tau, a_low)["P"]
        tesc = fp.escape_time(a_f)
        ts, ps = hold(P, a_f, 0.5 * tesc)
        x = ts / tesc
        t80 = float(np.interp(-0.80, -ps, x))
        pred = 0.5 + (ps[0] - 0.5) * np.exp(-2 * x)
        row = {"family": r["family"], "a_f": a_f, "tau_esc": tesc, "p_end": ps[0],
               "t80_over_tesc": t80, "t80_pred": 0.5 * np.log((ps[0] - 0.5) / 0.3),
               "max_dev_from_two_state": float(np.max(np.abs(ps - pred))),
               "p_at_0.1": float(np.interp(0.1, x, ps)), "p_at_0.5": float(ps[-1])}
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        out.append(row)
    with open(os.path.join(DATA, "retention_check.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
