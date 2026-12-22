"""Write the V22 macros to generated_values.tex.

- Sensitivity of the protocol-shape comparison (Fig. 6) to the release interval,
  from exp6_release_0.5.csv / exp6_release_2.0.csv against exp6_protocol_isosuccess.csv.
- Largest relative difference between work and heat in the Fig. 4 data.

Run after values_v19.py:  python code/values_v22.py
"""
import csv, os
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data")
rd = lambda n: list(csv.DictReader(open(os.path.join(D, n), encoding="utf-8")))
T0_SHAPE = 5.0 ** 0.5          # t0 = b^2 with b = 5^(1/4) in the shape runs

base = {(r["shape"], r["tau"]): float(r["Q_mean"]) for r in rd("exp6_protocol_isosuccess.csv")}
change = defaultdict(float)     # largest |dQ/Q| over shapes and both release changes, per duration
rank_ok = defaultdict(lambda: True)
for name in ("exp6_release_0.5.csv", "exp6_release_2.0.csv"):
    by_tau = defaultdict(dict)
    for r in rd(name):
        q = float(r["Q_mean"])
        change[r["tau"]] = max(change[r["tau"]], abs(q / base[(r["shape"], r["tau"])] - 1))
        by_tau[r["tau"]][r["shape"]] = q
    for tau, d in by_tau.items():
        if max(d, key=d.get) != "triangular" or min(d, key=d.get) != "jump_crawl":
            rank_ok[tau] = False
taus = sorted(change, key=float)
ok = [t for t in taus if change[t] < 0.10 and rank_ok[t]]
# largest duration such that every shorter duration also passes
upto = None
for t in taus:
    if t in ok:
        upto = t
    else:
        break
longest = taus[-1]

wq = 0.0
for name in ("barrier_control_vs_barrier.csv", "barrier_control_vs_duration.csv",
             "barrier_control_opt.csv", "tilt_only_opt.csv"):
    for r in rd(name):
        if r.get("W") and r.get("Q"):
            w, q = float(r["W"]), float(r["Q"])
            wq = max(wq, abs(w - q) / abs(w))

m = {
    "ReleaseOkTau": f"{float(upto) / T0_SHAPE:.0f}",
    "ReleaseLongTau": f"{float(longest) / T0_SHAPE:.0f}",
    "ReleaseLongChange": f"{100 * change[longest]:.0f}",
    "WorkHeatDiff": f"{int(100 * wq) + 1:d}",
}
START, END = "% --- V22 values (code/values_v22.py) ---", "% --- end V22 values ---"
path = os.path.join(ROOT, "generated_values.tex")
txt = open(path, encoding="utf-8").read()
if START in txt:
    txt = txt[:txt.index(START)] + txt[txt.index(END) + len(END):].lstrip("\n")
block = "\n".join([START] + [f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}" for k, v in m.items()] + [END])
open(path, "w", encoding="utf-8").write(txt.rstrip("\n") + "\n\n" + block + "\n")
for k, v in m.items():
    print(k, v)
print("max change per duration:", {round(float(t) / T0_SHAPE, 1): round(100 * change[t], 1) for t in taus})
