#!/usr/bin/env python3
"""
ctrl_plots_worker.py
Processes ONE HepMC file and saves control histograms in .npz format.
Called by HTCondor with:
  python3 ctrl_plots_worker.py <filepath> <sample_label> <job_index>

  <filepath>    : full path to the .hepmc file
  <sample_label>: "mpi_on" or "mpi_off" (or any identifier)
  <job_index>   : integer (0-9), used in the output filename
"""

import sys
import os
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import pyhepmc
import fastjet as fj
import vector
import numpy as np
from analysis.common.io.hepmc import get_max_abs_weight, read_event_weight

vector.register_awkward()

# =============================================================================
# ARGUMENTS
# =============================================================================
if len(sys.argv) != 4:
    print("Usage: python3 ctrl_plots_worker.py <filepath> <sample_label> <job_index>")
    sys.exit(1)

FILEPATH = sys.argv[1]
SAMPLE   = sys.argv[2]   # e.g., "mpi_on" or "mpi_off"
JOB_IDX  = int(sys.argv[3])

if not os.path.isfile(FILEPATH):
    print(f"ERROR: file not found: {FILEPATH}")
    sys.exit(1)

print(f"Worker started | file: {FILEPATH} | sample: {SAMPLE} | job: {JOB_IDX}")

# =============================================================================
# PARAMETERS (same as in the MPI analysis)
# =============================================================================
Z_MASS_WINDOW = (60.0, 120.0)   # GeV/c^2
MUON_PT_MIN   = 20.0            # GeV/c
MUON_ETA_MAX  = 2.5
JET_PT_MIN    = 20.0            # GeV/c
JET_ETA_MAX   = 2.0
JET_R         = 0.5

# Only charged particles for jet clustering (same as PRD)
CHARGED_STABLE_PIDS = {
    11, -11, 13, -13, 211, -211, 321, -321,
    2212, -2212, 3222, -3222, 3112, -3112,
    3312, -3312, 3334, -3334,
}
NEUTRINO_PIDS = {12, -12, 14, -14, 16, -16}

def is_charged_stable(pid):
    return abs(pid) in CHARGED_STABLE_PIDS

# =============================================================================
# BIN DEFINITIONS (adjust as needed)
# =============================================================================
BINS = {
    'z_mass'     : np.linspace(60, 120, 41),        # 40 bins
    'z_pt'       : np.linspace(0, 100, 41),         # 40 bins
    'z_y'        : np.linspace(-3, 3, 31),          # 30 bins
    'lead_mu_pt'  : np.linspace(20, 100, 41),
    'sublead_mu_pt': np.linspace(20, 100, 41),
    'lead_mu_eta' : np.linspace(-2.5, 2.5, 31),
    'sublead_mu_eta': np.linspace(-2.5, 2.5, 31),
    'jet_pt'     : np.linspace(20, 200, 37),        # 36 bins
    'jet_eta'    : np.linspace(-2.0, 2.0, 21),      # 20 bins
    'lead_jet_pt': np.linspace(20, 200, 37),
    'subjet_pt'  : np.linspace(20, 200, 37),
    'n_jets'     : np.arange(-0.5, 10.5, 1),        # 0..10
}

# List of observables to save
OBS_LIST = list(BINS.keys())

# =============================================================================
# INITIALISE ACCUMULATORS
# =============================================================================
# We store sum of weights and sum of weights^2 for each bin
hist = {obs: {'sumw': np.zeros(len(BINS[obs])-1),
              'sumw2': np.zeros(len(BINS[obs])-1)}
        for obs in OBS_LIST}
# Total event weight (after Z selection) for normalization
total_weight = 0.0

# =============================================================================
# EVENT LOOP
# =============================================================================
jet_def = fj.JetDefinition(fj.antikt_algorithm, JET_R)
MAX_ABS_WEIGHT = get_max_abs_weight()
n_weight_spikes = 0

with pyhepmc.open(FILEPATH) as f:
    for event in f:
        w, ok = read_event_weight(event, MAX_ABS_WEIGHT)
        if not ok:
            n_weight_spikes += 1
            continue

        # --- Muon selection (exactly two opposite-sign muons) ---
        muon_cands = []
        for p in event.particles:
            if p.status == 1 and abs(p.pid) == 13:
                v = vector.obj(px=p.momentum.px, py=p.momentum.py,
                               pz=p.momentum.pz, E=p.momentum.e)
                if v.pt > MUON_PT_MIN and abs(v.eta) < MUON_ETA_MAX:
                    muon_cands.append({'vec': v, 'pid': p.pid, 'id': p.id})

        if len(muon_cands) != 2:
            continue
        if muon_cands[0]['pid'] + muon_cands[1]['pid'] != 0:
            continue

        muon_cands.sort(key=lambda x: x['vec'].pt, reverse=True)
        m1, m2 = muon_cands[0]['vec'], muon_cands[1]['vec']
        z_boson = m1 + m2

        if not (Z_MASS_WINDOW[0] <= z_boson.mass <= Z_MASS_WINDOW[1]):
            continue

        # --- Fill Z and muon histograms ---
        def fill_hist(obs, value, weight):
            idx = np.searchsorted(BINS[obs], value, side='right') - 1
            if 0 <= idx < len(hist[obs]['sumw']):
                hist[obs]['sumw'][idx]  += weight
                hist[obs]['sumw2'][idx] += weight * weight

        fill_hist('z_mass', z_boson.mass, w)
        fill_hist('z_pt',   z_boson.pt,   w)
        fill_hist('z_y',    z_boson.rapidity, w)
        # Leading muon
        fill_hist('lead_mu_pt',  m1.pt,  w)
        fill_hist('lead_mu_eta', m1.eta, w)

        # Subleading muon
        fill_hist('sublead_mu_pt',  m2.pt,  w)
        fill_hist('sublead_mu_eta', m2.eta, w)

        total_weight += w

        # --- Jet clustering: charged particles, |eta|<2, exclude muons from Z ---
        z_mu_ids = {muon_cands[0]['id'], muon_cands[1]['id']}
        pj_parts = []
        for p in event.particles:
            if p.status != 1:
                continue
            if p.id in z_mu_ids:
                continue
            if abs(p.pid) in NEUTRINO_PIDS:
                continue
            if not is_charged_stable(p.pid):
                continue
            vp = vector.obj(px=p.momentum.px, py=p.momentum.py,
                            pz=p.momentum.pz, E=p.momentum.e)
            if abs(vp.eta) >= 2.0:
                continue
            pj_parts.append(fj.PseudoJet(p.momentum.px, p.momentum.py,
                                         p.momentum.pz, p.momentum.e))

        if not pj_parts:
            # Still fill n_jets = 0
            fill_hist('n_jets', 0, w)
            continue

        cluster = fj.ClusterSequence(pj_parts, jet_def)
        jets = sorted(
            [j for j in cluster.inclusive_jets(ptmin=JET_PT_MIN)
             if abs(j.eta()) < JET_ETA_MAX],
            key=lambda x: x.pt(), reverse=True
        )

        fill_hist('n_jets', len(jets), w)

        # Fill all jet pt and eta (each jet individually)
        for jet in jets:
            fill_hist('jet_pt',  jet.pt(), w)
            fill_hist('jet_eta', jet.eta(), w)

        # Leading and subleading jet pt
        if len(jets) >= 1:
            fill_hist('lead_jet_pt', jets[0].pt(), w)
        if len(jets) >= 2:
            fill_hist('subjet_pt', jets[1].pt(), w)

# =============================================================================
# SAVE OUTPUT
# =============================================================================
out_name = f"ctrl_{SAMPLE}_{JOB_IDX}.npz"

# Prepare data dictionary for npz
save_dict = {
    'total_weight': np.array([total_weight]),
    'sample': SAMPLE,
}
for obs in OBS_LIST:
    save_dict[f'{obs}_bins'] = BINS[obs]
    save_dict[f'{obs}_sumw'] = hist[obs]['sumw']
    save_dict[f'{obs}_sumw2'] = hist[obs]['sumw2']

np.savez(out_name, **save_dict)

print(f"Saved: {out_name} | total_weight = {total_weight:.1f}")
if n_weight_spikes > 0:
    print(f"[WARN] Ignorados {n_weight_spikes} evento(s) com |w| > {MAX_ABS_WEIGHT:g} (DECISION-007)")