"""Write the V18 macros (tilt-only estimate) to generated_values.tex.

Run after tilt_theory.py and values_v17.py:  python code/values_v18.py
Replaces the block between the V18 markers; the V16 and V17 macros above it are kept.
"""
import csv, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fp_solver import escape_time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data")
rd = lambda n: list(csv.DictReader(open(os.path.join(D, n), encoding="utf-8")))
f = lambda r, k: float(r[k])

th = rd("tilt_theory.csv")
pts = {(round(f(r, "a_f"), 3), round(f(r, "tau"), 3)): r for r in th if r["scan"] == "points" and r["W_theory"]}
opt = {}
for r in rd("tilt_only_opt.csv"):
    if r["protocol"].startswith("opt"):
        k = (round(f(r, "a_f"), 3), round(f(r, "tau"), 3))
        opt[k] = min(opt.get(k, 1e9), f(r, "W"))
dev = [f(pts[k], "W_theory") / opt[k] - 1 for k in pts]
k12 = sorted(k for k in pts if k[1] == 12.0)
k8 = sorted((k for k in pts if k[0] == 8.0), key=lambda k: k[1])
w12 = [f(pts[k], "W_theory") for k in k12]
dec = math.log10(escape_time(k12[-1][0]) / escape_time(k12[0][0]))
lim = [f(r, "W_theory") for r in th if r["scan"] == "limit"]
p = 0.9
dur = [r for r in th if r["scan"] == "duration"]

m = {
    "TheoryTwelveMin": f"{w12[0]:.1f}", "TheoryTwelveMid": f"{w12[1]:.1f}", "TheoryTwelveMax": f"{w12[2]:.1f}",
    "TheoryDevMin": f"{100 * min(dev):.0f}", "TheoryDevMax": f"{100 * max(dev):.0f}",
    "TheoryLamRatioMin": f"{min(f(pts[k], 'lam_ratio') for k in k12):.2f}",
    "TheoryLamRatioMax": f"{max(f(pts[k], 'lam_ratio') for k in k12):.2f}",
    "TheorySlope": f"{(w12[2] - w12[0]) / dec:.1f}",
    "TheoryPerKT": f"{(w12[2] - w12[0]) / (k12[2][0] - k12[0][0]):.1f}",
    "TheoryAsymSlope": f"{3 * p * math.log(10):.1f}",
    "TheoryLimitRatio": f"{max(lim):.2f}",
    "TheoryTauMin": f"{min(f(r, 'tau') for r in dur):.1f}",
    "TheoryMid": f"{f(pts[k8[0]], 'W_theory'):.1f}", "TheoryLong": f"{f(pts[k8[1]], 'W_theory'):.1f}",
    "TheoryThirtyDecades": f"{round(30 * 3 * p * math.log(10), -1):.0f}",
}
START, END = "% --- V18 values (code/values_v18.py) ---", "% --- end V18 values ---"
path = os.path.join(ROOT, "generated_values.tex")
txt = open(path, encoding="utf-8").read()
if START in txt:
    txt = txt[:txt.index(START)] + txt[txt.index(END) + len(END):].lstrip("\n")
block = "\n".join([START] + [f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}" for k, v in m.items()] + [END])
open(path, "w", encoding="utf-8").write(txt.rstrip("\n") + "\n\n" + block + "\n")
for k, v in m.items():
    print(k, v)
