"""Write the V19 macros (round-3 runs requested by Mark) to generated_values.tex.

Run after round3_runs.py, tilt_theory.py, values_v17.py and values_v18.py:  python code/values_v19.py
"""
import csv, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fp_solver import escape_time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data")
rd = lambda n: list(csv.DictReader(open(os.path.join(D, n), encoding="utf-8")))
f = lambda r, k: float(r[k])

r3 = rd("round3_runs.csv")
th = rd("tilt_theory.csv")
ex3 = rd("exp3_barrier_lifetime.csv")
ex1 = rd("exp1b_target_summary.csv")
pick = lambda rows, a: min(rows, key=lambda r: abs(f(r, "a_f" if "a_f" in r else "barrier") - a))
lo, hi = 5.409090909090909, 14.0
dec = math.log10(escape_time(hi) / escape_time(lo))

g15 = {round(f(r, "tau"), 3): f(r, "Q") for r in r3 if r["scan"] == "grey15"}
q15 = {round(f(r, "tau"), 3): f(r, "Q_at_target") for r in ex1}
fast = [r for r in r3 if r["scan"] == "fast"]
mix = [r for r in r3 if r["scan"] == "mixed"]
slope = lambda rows, key: (f(pick(rows, hi), key) - f(pick(rows, lo), key)) / dec
s12, s2, smix = slope(ex3, "Q_mean"), slope(fast, "Q"), slope(mix, "Q")

# estimate against the triangular pulse (three barrier scans, barriers 5.4-14)
ratios = []
for scan, sim, key in (("barrier", ex3, "Q_mean"), ("barrier2", fast, "Q"), ("mixed12", mix, "Q")):
    t = [r for r in th if r["scan"] == scan]
    for a in (lo, 9.090909090909092, hi):
        ratios.append(1 - f(pick(t, a), "W_theory") / f(pick(sim, a), key))

rel = {(r["family"], round(f(r, "target"), 3)): f(r, "Q") for r in r3 if r["scan"] == "reliab"}
inc = lambda fam: rel[(fam, 0.99)] - rel[(fam, 0.9)]
qref = lambda p: math.log(2) + p * math.log(p) + (1 - p) * math.log(1 - p)

m = {
    "GreyFastRatio": f"{100 * (1 - g15[0.01] / q15[0.01]):.0f}",
    "GreyTenQ": f"{g15[10.0]:.0f}",
    "SlopeTwelve": f"{s12:.1f}", "SlopeTwo": f"{s2:.1f}", "SlopeMixed": f"{smix:.1f}",
    "SlopeKnownPerMoved": f"{s12 / 0.9:.1f}", "SlopeMixedPerMoved": f"{smix / 0.4:.1f}",
    "TheoryBelowMin": f"{100 * min(ratios):.0f}", "TheoryBelowMax": f"{100 * max(ratios):.0f}",
    "RelTriNine": f"{rel[('tri', 0.9)]:.1f}", "RelTriNN": f"{rel[('tri', 0.99)]:.1f}",
    "RelLabNine": f"{rel[('labile', 0.9)]:.1f}", "RelLabNN": f"{rel[('labile', 0.99)]:.1f}",
    "RelTriInc": f"{inc('tri'):.1f}", "RelRampInc": f"{inc('ramp_0.1'):.1f}", "RelLabInc": f"{inc('labile'):.1f}",
    "RelQrefInc": f"{qref(0.99) - qref(0.9):.2f}",
}
START, END = "% --- V19 values (code/values_v19.py) ---", "% --- end V19 values ---"
path = os.path.join(ROOT, "generated_values.tex")
txt = open(path, encoding="utf-8").read()
if START in txt:
    txt = txt[:txt.index(START)] + txt[txt.index(END) + len(END):].lstrip("\n")
block = "\n".join([START] + [f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}" for k, v in m.items()] + [END])
open(path, "w", encoding="utf-8").write(txt.rstrip("\n") + "\n\n" + block + "\n")
for k, v in m.items():
    print(k, v)
