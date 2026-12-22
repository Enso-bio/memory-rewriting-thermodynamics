"""Print every number quoted in the text, from the V16 data."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_solver as fp
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
R = lambda n: list(csv.DictReader(open(os.path.join(D, n), encoding="utf-8")))
f = float

print("== Fig. 2 (a=1.5) and a=6")
b = {f(r["a"]): r for r in R("finite_time_bounds.csv")}
for name, a in (("exp1b_target_summary.csv", 1.5), ("exp1b_target_summary_a6.csv", 6.0)):
    w2, ce = f(b[a]["W2sq_local_eq"]), f(b[a]["C_edge"])
    for r in sorted(R(name), key=lambda r: f(r["tau"])):
        t, q, w = f(r["tau"]), f(r["Q_at_target"]), f(r["W_at_target"])
        print(f" a={a} tau={t:6.2f} p={f(r['p_target_eval']):.3f} Q={q:8.3f}+-{f(r['Q_at_target_sd']):.3f} W-Q={w-q:+.3f} "
              f"Q*tau={q*t:6.2f} lam={f(r['lambda_at_target']):7.2f}  Q/bound_leq={q/(0.368+w2/t):.2f} Q/bound_min={q/(0.368+ce/t):.2f}")
print(" tau_esc(1.5)=%.3f tau_esc(6)=%.1f tau_esc(5)=%.2f tau_esc(8)=%.0f" % tuple(fp.escape_time(a) for a in (1.5, 6, 5, 8)))

print("== Fig. 3 barrier sweep")
rr = sorted(R("exp3_barrier_lifetime.csv"), key=lambda r: f(r["barrier"]))
te = [fp.escape_time(f(r["barrier"])) for r in rr]
for r, t in zip(rr, te):
    print(f" dU={f(r['barrier']):6.2f} tau_esc={t:10.4g} lam={f(r['lam_star']):6.2f} p={f(r['p_success']):.3f} Q={f(r['Q_mean']):6.2f}")
hi = [(np.log10(t), f(r["Q_mean"]), f(r["barrier"])) for r, t in zip(rr, te) if f(r["barrier"]) > 5]
sl = np.polyfit([h[0] for h in hi], [h[1] for h in hi], 1)[0]
sb = np.polyfit([h[2] for h in hi], [h[1] for h in hi], 1)[0]
print(f" slope above 5 kT: {sl:.2f} kT per decade of lifetime, {sb:.2f} kT per kT of barrier; p range {min(f(r['p_success']) for r in rr):.3f}-{max(f(r['p_success']) for r in rr):.3f}")

print("== Barrier control at tau=12")
d = R("barrier_control_vs_barrier.csv")
lab = sorted([r for r in d if r["family"] == "labile"], key=lambda r: f(r["a_f"]))
tri = sorted([r for r in d if r["family"] == "tri"], key=lambda r: f(r["a_f"]))
hi = [(np.log10(f(r["tau_esc"])), f(r["Q"])) for r in lab if f(r["a_f"]) > 5]
print(f" labile slope above 5 kT: {np.polyfit([h[0] for h in hi],[h[1] for h in hi],1)[0]:.3f} kT/decade; Q range {min(h[1] for h in hi):.2f}-{max(h[1] for h in hi):.2f}; "
      f"a_low {min(f(r['a_low']) for r in lab if f(r['a_f'])>5):.2f}-{max(f(r['a_low']) for r in lab if f(r['a_f'])>5):.2f}")
print(" ratio tri/labile at dU=14: %.1f ; at 5.4: %.1f" % (f(tri[-1]["Q"]) / f(lab[-1]["Q"]), f(tri[4]["Q"]) / f(lab[4]["Q"])))
ts = [r for r in R("time_symmetric_bound.csv") if r["start"] == "left"]
print(" t-sym bound / W:", [round(f(r["W_tsym_bound"]) / f(r["W"]), 2) for r in ts])

print("== Shapes (dU=5)")
t0 = 5 ** 0.5
sh = R("exp6_protocol_isosuccess.csv") + R("exp6_protocol_isosuccess_long.csv")
taus = sorted({round(f(r["tau"]), 2) for r in sh})
for t in taus:
    q = {r["shape"]: f(r["Q_mean"]) for r in sh if round(f(r["tau"]), 2) == t and abs(f(r["target_error"])) <= 0.01}
    four = [v for k, v in q.items() if k != "triangular"]
    print(f" tau_d={t/t0:6.1f} t0: " + " ".join(f"{k[:5]}={v:5.2f}" for k, v in sorted(q.items(), key=lambda kv: kv[1])) + f"  spread4={max(four)-min(four):.2f}")
for s in ("linear", "constant", "s_curve", "jump_crawl", "triangular"):
    q = sorted([(f(r["tau"]), f(r["Q_mean"])) for r in R("exp6_protocol_isosuccess.csv") if r["shape"] == s])
    print(f"  {s}: Q(1.3)/Q(13) = {q[0][1]/q[-1][1]:.2f}")
print(" accepted main %d/45, long %d/20" % (sum(abs(f(r["target_error"])) <= 0.01 for r in R("exp6_protocol_isosuccess.csv")),
                                             sum(abs(f(r["target_error"])) <= 0.01 for r in R("exp6_protocol_isosuccess_long.csv"))))
main = R("exp6_protocol_isosuccess.csv")
for rel in ("0.5", "2.0"):
    o = R(f"exp6_release_{rel}.csv"); ch = []; cheapest = []; worst = []
    for t in sorted({round(f(r["tau"]), 2) for r in main}):
        q = {r["shape"]: f(r["Q_mean"]) for r in o if round(f(r["tau"]), 2) == t and abs(f(r["target_error"])) <= 0.01}
        q1 = {r["shape"]: f(r["Q_mean"]) for r in main if round(f(r["tau"]), 2) == t}
        ch += [q[k] / q1[k] - 1 for k in q]
        cheapest.append(min(q, key=q.get)); worst.append(max(q, key=q.get))
    print(f" release x{rel}: change {100*min(ch):+.0f}..{100*max(ch):+.0f}% (mean |{100*np.mean(np.abs(ch)):.1f}|%); cheapest {set(cheapest)}; most expensive {set(worst)}")
tt = sorted([(f(r["tau"]), f(r["Q_mean"])) for r in R("exp6_triangular_total.csv")])
tm = sorted([(f(r["tau"]), f(r["Q_mean"])) for r in main if r["shape"] == "triangular"])
jc = sorted([(f(r["tau"]), f(r["Q_mean"])) for r in main if r["shape"] == "jump_crawl"])
print(" triangular over total interval vs triangular+wait:", [round(a[1] / b_[1] - 1, 3) for a, b_ in zip(tt, tm)])
print(" triangular(total) minus jump-crawl:", [round(a[1] - c[1], 2) for a, c in zip(tt, jc)])

print("== Barrier control map (saving = best tilt-only / barrier lowered)")
mp = R("barrier_control_map.csv")
T = sorted({f(r["tau"]) for r in mp})
print("   tau   " + " ".join(f"{t:6.2f}" for t in T))
for a in sorted({f(r["a_f"]) for r in mp}):
    q = lambda fam, t: next(f(r["Q"]) for r in mp if r["family"] == fam and f(r["a_f"]) == a and f(r["tau"]) == t)
    lab = [q("labile", t) for t in T]; til = [min(q(k, t) for k in ("tri", "ramp_0.1", "ramp_0.05")) for t in T]
    print(f" dU={a:4.1f} Q_lab " + " ".join(f"{v:6.2f}" for v in lab))
    print(f"         Q_tilt" + " ".join(f"{v:6.2f}" for v in til))
    print(f"         ratio " + " ".join(f"{u / v:6.2f}" for u, v in zip(til, lab)))
