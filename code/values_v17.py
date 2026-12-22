"""Write the V17 macros (three-state matching, retention check) to generated_values.tex.

Run after three_state_matched.py, retention_check.py, barrier_control_opt.py and
energy_budget_v17.py:  python code/values_v17.py
Replaces the block between the V17 markers; the V16 macros above it are kept.
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data")
rd = lambda n: list(csv.DictReader(open(os.path.join(D, n), encoding="utf-8")))

th = rd("three_state_matched.csv")
two = [r for r in th if r["rule"] == "two_state"][0]
pas = [r for r in th if r["rule"] == "passage" and r["Q"]]
ret = [r for r in th if r["rule"] == "retention" and r["Q"]]
f = lambda r, k: float(r[k])
rq = min(ret, key=lambda r: f(r, "Q"))
three = pas + ret
ret_chk = rd("retention_check.csv")

m = {
    "ThreeMemLifeMax": f"{max(f(r, 'tau_mem') for r in pas):.0f}",
    "ThreeRetUR": f"{f(ret[0], 'UR'):.1f}",
    "ThreeRetQMin": f"{f(rq, 'Q'):.1f}",
    "ThreeRetRatioMin": f"{f(rq, 'ratio'):.1f}",
    "ThreeQTargetMin": f"{min(f(r, 'q_target') for r in three):.2f}",
    "ThreeQTargetMax": f"{max(f(r, 'q_target') for r in three):.2f}",
    "ThreeWrefMax": f"{max(f(r, 'W_ref') for r in three):.1f}",
    "ThreePasExcessMin": f"{min(f(r, 'W_excess') for r in pas):.1f}",
    "ThreeRetExcessMin": f"{min(f(r, 'W_excess') for r in ret):.1f}",
    "ThreeTwoExcess": f"{f(two, 'W_excess'):.1f}",
    "RetentionTEightyMin": f"{min(f(r, 't80_over_tesc') for r in ret_chk):.3f}",
    "RetentionTEightyMax": f"{max(f(r, 't80_over_tesc') for r in ret_chk):.3f}",
}
import math
from fp_solver import escape_time
opt = rd("barrier_control_opt.csv")
o = lambda prot, a, t: [r for r in opt if r["protocol"] == prot and abs(f(r, "a_f") - a) < 0.01
                        and abs(f(r, "tau") - t) < 0.01][0]
o12 = sorted([r for r in opt if r["protocol"] == "opt" and f(r, "tau") == 12.0], key=lambda r: f(r, "a_f"))
lo, hi = o12[0], o12[-1]
slope = (f(hi, "W") - f(lo, "W")) / math.log10(escape_time(f(hi, "a_f")) / escape_time(f(lo, "a_f")))
bar = rd("barrier_control_vs_barrier.csv")
tri14 = [r for r in bar if r["family"] == "tri" and abs(f(r, "a_f") - 14) < 0.01][0]
dur = rd("barrier_control_vs_duration.csv")
taus8 = sorted({f(r, "tau") for r in opt if f(r, "a_f") == 8.0})
def tilt_best(t):
    return min(f(r, "Q") for r in dur if r["family"] in ("tri", "ramp_0.1") and abs(f(r, "tau") - t) < 0.01 and r["Q"])
gain12 = [1 - f(r, "W") / f(o("equal", f(r, "a_f"), 12.0), "Q") for r in o12]
m.update({
    "OptTwelveMin": f"{f(lo, 'W'):.2f}", "OptTwelveMid": f"{f(o12[1], 'W'):.2f}", "OptTwelveMax": f"{f(hi, 'W'):.2f}",
    "OptGainMin": f"{100 * min(gain12):.0f}", "OptGainMax": f"{100 * max(gain12):.0f}",
    "OptSlope": f"{slope:.2f}", "OptSavingHigh": f"{f(tri14, 'Q') / f(hi, 'W'):.0f}",
    "OptFastTau": f"{taus8[0]:.1f}", "OptFastEqual": f"{f(o('equal', 8.0, taus8[0]), 'Q'):.0f}",
    "OptFast": f"{f(o('opt', 8.0, taus8[0]), 'W'):.1f}",
    "OptFastSaving": f"{tilt_best(taus8[0]) / f(o('opt', 8.0, taus8[0]), 'W'):.1f}",
    "OptMidTau": f"{taus8[1]:.1f}", "OptMidEqual": f"{f(o('equal', 8.0, taus8[1]), 'Q'):.1f}",
    "OptMid": f"{f(o('opt', 8.0, taus8[1]), 'W'):.1f}",
    "OptLongTau": f"{taus8[2]:.0f}", "OptLongEqual": f"{f(o('equal', 8.0, taus8[2]), 'Q'):.2f}",
    "OptLong": f"{f(o('opt', 8.0, taus8[2]), 'W'):.2f}",
})
# fair comparison: tilt-only optimised with the same effort (tilt_only_opt.py)
tt = {}
for r in rd("tilt_only_opt.csv"):
    if r["protocol"].startswith("opt"):
        k = (round(f(r, "a_f"), 3), round(f(r, "tau"), 3))
        tt[k] = min(tt.get(k, 1e9), f(r, "W"))
def simple_tilt(a, t):
    src = bar if t == 12.0 else dur
    fams = ("tri", "ramp_0.25", "ramp_0.1", "ramp_0.05")
    return min(f(r, "W") for r in src if r["family"] in fams and r["W"]
               and abs(f(r, "a_f") - a) < 0.01 and abs(f(r, "tau") - t) < 0.01)
optW = {(round(f(r, "a_f"), 3), round(f(r, "tau"), 3)): f(r, "W") for r in opt if r["protocol"] == "opt"}
gains = [1 - w / simple_tilt(a, t) for (a, t), w in tt.items()]
k12 = sorted(k for k in tt if k[1] == 12.0)
k8 = sorted((k for k in tt if k[0] == 8.0), key=lambda k: k[1])
tslope = (tt[k12[-1]] - tt[k12[0]]) / math.log10(escape_time(k12[-1][0]) / escape_time(k12[0][0]))
sv = {k: tt[k] / optW[k] for k in tt}
m.update({
    "TiltOptGainMin": f"{100 * min(gains):.0f}", "TiltOptGainMax": f"{100 * max(gains):.0f}",
    "TiltOptTwelveMin": f"{tt[k12[0]]:.1f}", "TiltOptTwelveMid": f"{tt[k12[1]]:.1f}",
    "TiltOptTwelveMax": f"{tt[k12[2]]:.1f}", "TiltOptSlope": f"{tslope:.1f}",
    "FairSaveTwelveMin": f"{sv[k12[0]]:.0f}", "FairSaveTwelveMax": f"{sv[k12[2]]:.0f}",
    "FairSaveFast": f"{sv[k8[0]]:.1f}", "FairSaveMid": f"{sv[k8[1]]:.1f}", "FairSaveLong": f"{sv[k8[2]]:.0f}",
})
eb = {r["quantity"]: float(r["value"]) for r in rd("energy_budget_v17.csv")}
def sci(x, d=1):
    e = math.floor(math.log10(abs(x))); return f"{x / 10 ** e:.{d}f}\\times10^{{{e}}}"
renew = {   # V16 macros whose values change with the V17 energy budget
    "RewriteHourJ": sci(eb["J_rewrite_neuron_hour"]),
    "RewriteSignalFraction": sci(eb["rewrite_share"]),
    "RewriteSignalPercent": f"{100 * eb['rewrite_share']:.2f}\\%",
    "SensitivityPctMin": f"{100 * eb['sensitivity_share_min']:.3f}\\%",
    "SensitivityPctMax": f"{100 * eb['sensitivity_share_max']:.1f}\\%",
}
m.update({"RewriteSynapseJ": sci(eb["J_per_synapse"]), "RewriteSynapseATP": sci(eb["ATP_per_synapse"], 0),
          "RewriteSynapseAA": sci(eb["amino_acids_per_synapse"], 0),
          "RewriteSynapseProteins": sci(eb["equivalent_300aa_proteins"])})
START, END = "% --- V17 values (code/values_v17.py) ---", "% --- end V17 values ---"
path = os.path.join(ROOT, "generated_values.tex")
txt = open(path, encoding="utf-8").read()
if START in txt:
    txt = txt[:txt.index(START)] + txt[txt.index(END) + len(END):].lstrip("\n")
block = "\n".join([START] + [f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}" for k, v in m.items()]
                  + [f"\\renewcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}" for k, v in renew.items()] + [END])
m.update(renew)
open(path, "w", encoding="utf-8").write(txt.rstrip("\n") + "\n\n" + block + "\n")
for k, v in m.items():
    print(k, v)
