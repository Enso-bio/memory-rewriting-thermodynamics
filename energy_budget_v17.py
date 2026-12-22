"""Biological energy scenario of the Discussion (V17): protein made per potentiated synapse
estimated from measured quantities instead of an assumed copy number.

  M_PSD   = 1.1 GDa      mass of an average postsynaptic density, rat forebrain (Chen et al. 2005)
  growth  = 0.5          late, protein-synthesis-dependent growth of the PSD scaffold after
                         single-spine LTP, ~1.5x at 90-150 min (Homer1b-GFP; Bosch et al. 2014, Fig. 8B)
  m_aa    = 110 Da       mean mass of an amino-acid residue
  4 ATP equivalents per amino acid incorporated (Lehninger)

Assumptions (stated in the text): the whole PSD grows like the tagged scaffold protein, all added
protein is newly synthesised, the forebrain-average PSD applies, the rest of the spine is not counted.
Sensitivity: 1e6 ... 1e7 amino acids per synapse, 1 ... 20 % of synapses.

Updates the rewrite entries of data/feasibility_ladder.csv (the other entries are unchanged) and
writes data/energy_budget_v17.csv.  Usage:  python code/energy_budget_v17.py
"""
import csv, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
NA = 6.02214076e23
E_ATP = 50.0e3 / NA                                   # J per ATP, as in the V16 scenario
kT = 1.380649e-23 * 310.0

M_PSD, GROWTH, M_AA, ATP_PER_AA = 1.1e9, 0.5, 110.0, 4
SYN, FRAC, WINDOW = 1.0e4, 0.10, 3600.0
SIGNAL_RATE = 20.4e-6 * NA / 60.0 / 9.2e7             # ATP per neuron per s (Howarth 2012; Attwell & Laughlin 2001)

aa = GROWTH * M_PSD / M_AA
atp_syn = aa * ATP_PER_AA
atp_hour = atp_syn * SYN * FRAC
atp_signal_hour = SIGNAL_RATE * WINDOW
share = atp_hour / atp_signal_hour

sens = [aa_ * ATP_PER_AA * SYN * f / atp_signal_hour for aa_ in (1e6, 1e7) for f in (0.01, 0.20)]

with open(os.path.join(D, "feasibility_ladder.csv"), newline="", encoding="utf-8") as f:
    ladder = list(csv.DictReader(f))
q_sim = [float(r["energy_J"]) for r in ladder if r["quantity"].startswith("Simulated heat")][0]
for r in ladder:
    if r["quantity"] == "Persistent rewrite, per synapse":
        e = atp_syn * E_ATP
    elif r["quantity"] == "Integrated rewrite load, per neuron/hr":
        e = atp_hour * E_ATP
    else:
        continue
    r.update({"energy_J": e, "energy_kT": e / kT, "energy_ATP": e / E_ATP})
with open(os.path.join(D, "feasibility_ladder.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(ladder[0])); w.writeheader(); w.writerows(ladder)

out = {"PSD_mass_Da": M_PSD, "PSD_growth": GROWTH, "amino_acids_per_synapse": aa,
       "equivalent_300aa_proteins": aa / 300, "ATP_per_synapse": atp_syn,
       "J_per_synapse": atp_syn * E_ATP, "J_rewrite_neuron_hour": atp_hour * E_ATP,
       "J_signal_neuron_hour": atp_signal_hour * E_ATP, "rewrite_share": share,
       "ratio_synapse_to_model_heat": atp_syn * E_ATP / q_sim,
       "sensitivity_share_min": min(sens), "sensitivity_share_max": max(sens)}
with open(os.path.join(D, "energy_budget_v17.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["quantity", "value"]); w.writerows(out.items())
for k, v in out.items():
    print(f"{k:32s} {v:.4g}")
