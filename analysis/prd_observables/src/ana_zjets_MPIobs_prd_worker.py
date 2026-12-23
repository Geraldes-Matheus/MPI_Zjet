"""
ana_zjets_MPIobs_prd_worker.py
Processes ONE HepMC file and saves the results in .npz format.
Called by HTCondor with:
  python3 ana_zjets_MPIobs_prd_worker.py <filepath> <mpi_label> <job_index>

  <filepath>  : full path to the .hepmc file
  <mpi_label> : "on", "off" or "mix"
  <job_index> : integer (0-9), used in the output filename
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
    print("Usage: python3 ana_zjets_MPIobs_prd_worker.py <filepath> <on|off> <job_index>")
    sys.exit(1)

FILEPATH  = sys.argv[1]
MPI_LABEL = sys.argv[2]   # "on" or "off"
JOB_IDX   = int(sys.argv[3])

if not os.path.isfile(FILEPATH):
    print(f"ERROR: file not found: {FILEPATH}")
    sys.exit(1)

if MPI_LABEL not in ("on", "off", "mix"):
    print(f"ERROR: label must be 'on', 'off' or 'mix', got: {MPI_LABEL}")
    sys.exit(1)

print(f"Worker started | file: {FILEPATH} | MPI: {MPI_LABEL} | job: {JOB_IDX}")

# =============================================================================
# PARAMETERS — PRD 93, 054019, Sec. II B
# =============================================================================
# Muon and Z mass selection
Z_MASS_WINDOW = (60.0, 120.0)   # GeV/c^2
MUON_PT_MIN   = 20.0            # GeV/c
MUON_ETA_MAX  = 2.5

# Jet selection
JET_PT_MIN  = 20.0              # GeV/c  — final jet cut
JET_ETA_MAX = 2.0               # |eta_jet| < 2.0
JET_R       = 0.5               # anti-kt R=0.5  (PRD Sec. II B)

# MPI-enhanced cut
Z_PT_CUT = 10.0                 # GeV/c

# Inputs for jet clustering: only CHARGED particles with |eta| < 2.
CHARGED_STABLE_PIDS = {
    11, -11,          # e+/e-
    13, -13,          # mu+/mu-  (non-Z)
    211, -211,        # pi+/pi-
    321, -321,        # K+/K-
    2212, -2212,      # p/pbar
    3222, -3222,      # Sigma+/Sigma-
    3112, -3112,      # Sigma-/Sigma+
    3312, -3312,      # Xi-/Xi+
    3334, -3334,      # Omega-/Omega+
}

# Neutrinos: always exclude (invisible)
NEUTRINO_PIDS = {12, -12, 14, -14, 16, -16}

def is_charged_stable(pid):
    return abs(pid) in CHARGED_STABLE_PIDS


# =============================================================================
# BINS (must be identical in worker and merge scripts)
# =============================================================================
BINS = {
    'multiplicity': np.arange(-0.5, 15.5, 1),
    'delta_pt_rel': np.linspace(0, 1, 11),
    'delta_s':      np.linspace(0, np.pi, 11),
}

OBS_LIST      = ['multiplicity', 'delta_pt_rel', 'delta_s']
SCENARIO_LIST = ['inclusive', 'enhanced']
 

# =============================================================================
# ACCUMULATORS
# Structure: acc[scenario][obs] = {'sum_w': array, 'sum_w2': array}
#
# NORMALIZERS — separated by observable:
#   multiplicity : all events with selected Z
#   delta_pt_rel : events with >= 2 jets
#   delta_s      : events with >= 2 jets AND mag > 1 GeV
# =============================================================================

def make_acc():
    acc = {}
    for scenario in SCENARIO_LIST:
        acc[scenario] = {}
        for obs in OBS_LIST:
            n = len(BINS[obs]) - 1
            acc[scenario][obs] = {
                'sum_w':  np.zeros(n),
                'sum_w2': np.zeros(n),
            }
    return acc
 
acc     = make_acc()
total_w = {s: {obs: 0.0 for obs in OBS_LIST} for s in SCENARIO_LIST}
n_events = {s: {obs: 0   for obs in OBS_LIST} for s in SCENARIO_LIST}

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
        
 
        # --- Muon selection ---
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
        m1, m2   = muon_cands[0]['vec'], muon_cands[1]['vec']
        z_mu_ids = {muon_cands[0]['id'], muon_cands[1]['id']}
        z_boson  = m1 + m2
 
        if not (Z_MASS_WINDOW[0] <= z_boson.mass <= Z_MASS_WINDOW[1]):
            continue

        # --- Inputs for clustering (charged, |eta| < 2) ---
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

        # --- Clustering ---
        cluster = fj.ClusterSequence(pj_parts, jet_def)
        jets = sorted(
            [j for j in cluster.inclusive_jets(ptmin=JET_PT_MIN)
             if abs(j.eta()) < JET_ETA_MAX],
            key=lambda x: x.pt(), reverse=True
        )

        # --- Observables ---
        dpt, ds = None, None
        if len(jets) >= 2:
            j1, j2   = jets[0], jets[1]
            dpt      = (np.sqrt((j1.px()+j2.px())**2 + (j1.py()+j2.py())**2)
                        / (j1.pt() + j2.pt()))
            dijet_px = j1.px() + j2.px()
            dijet_py = j1.py() + j2.py()
            mag      = z_boson.pt * np.sqrt(dijet_px**2 + dijet_py**2)
            if mag > 0.0:
                dot = z_boson.px * dijet_px + z_boson.py * dijet_py
                ds  = float(np.arccos(np.clip(dot / mag, -1.0, 1.0)))

        # --- Fill accumulators ---
        def fill(scenario):
            # ------------------------------------------------------------------
            # multiplicity: ALL events with Z are included
            # normalizer = all events with Z
            # ------------------------------------------------------------------
            total_w[scenario]['multiplicity']  += w
            n_events[scenario]['multiplicity'] += 1
            idx = np.searchsorted(BINS['multiplicity'], len(jets), side='right') - 1
            #if 0 <= idx < len(BINS['multiplicity']) - 1:
            idx = int(np.clip(idx, 0, len(BINS['multiplicity']) - 2))
            acc[scenario]['multiplicity']['sum_w'][idx]  += w
            acc[scenario]['multiplicity']['sum_w2'][idx] += w * w
 
            # ------------------------------------------------------------------
            # delta_pt_rel: only events with >= 2 jets
            # normalizer = events with >= 2 jets
            # ------------------------------------------------------------------
            if dpt is not None:
                total_w[scenario]['delta_pt_rel']  += w
                n_events[scenario]['delta_pt_rel'] += 1
                idx = np.searchsorted(BINS['delta_pt_rel'], dpt, side='right') - 1
                #if 0 <= idx < len(BINS['delta_pt_rel']) - 1:
                idx = int(np.clip(idx, 0, len(BINS['delta_pt_rel']) - 2))
                acc[scenario]['delta_pt_rel']['sum_w'][idx]  += w
                acc[scenario]['delta_pt_rel']['sum_w2'][idx] += w * w
 
            # ------------------------------------------------------------------
            # delta_s: only events with >= 2 jets AND mag > 1 GeV
            # normalizer = events with >= 2 jets AND mag > 1 GeV
            # ------------------------------------------------------------------
            if ds is not None:
                total_w[scenario]['delta_s']  += w
                n_events[scenario]['delta_s'] += 1
                idx = np.searchsorted(BINS['delta_s'], ds, side='right') - 1
                #if 0 <= idx < len(BINS['delta_s']) - 1:
                idx = int(np.clip(idx, 0, len(BINS['delta_s']) - 2))
                acc[scenario]['delta_s']['sum_w'][idx]  += w
                acc[scenario]['delta_s']['sum_w2'][idx] += w * w
        fill('inclusive')
        if z_boson.pt < Z_PT_CUT:
            fill('enhanced')

# =============================================================================
# SAVE OUTPUT
# =============================================================================
out_name = f"partial_prd_{MPI_LABEL}_{JOB_IDX}.npz"
 
np.savez(
    out_name,
    # bins
    bins_multiplicity = BINS['multiplicity'],
    bins_delta_pt_rel = BINS['delta_pt_rel'],
    bins_delta_s      = BINS['delta_s'],
 
    # normalizers per observable (6 inclusive + 6 enhanced = 12)
    total_w_inc_mult = np.array([total_w['inclusive']['multiplicity']]),
    total_w_inc_dpt  = np.array([total_w['inclusive']['delta_pt_rel']]),
    total_w_inc_ds   = np.array([total_w['inclusive']['delta_s']]),
    total_w_enh_mult = np.array([total_w['enhanced']['multiplicity']]),
    total_w_enh_dpt  = np.array([total_w['enhanced']['delta_pt_rel']]),
    total_w_enh_ds   = np.array([total_w['enhanced']['delta_s']]),
 
    # inclusive accumulators
    inc_mult_sumw  = acc['inclusive']['multiplicity']['sum_w'],
    inc_mult_sumw2 = acc['inclusive']['multiplicity']['sum_w2'],
    inc_dpt_sumw   = acc['inclusive']['delta_pt_rel']['sum_w'],
    inc_dpt_sumw2  = acc['inclusive']['delta_pt_rel']['sum_w2'],
    inc_ds_sumw    = acc['inclusive']['delta_s']['sum_w'],
    inc_ds_sumw2   = acc['inclusive']['delta_s']['sum_w2'],
 
    # enhanced accumulators
    enh_mult_sumw  = acc['enhanced']['multiplicity']['sum_w'],
    enh_mult_sumw2 = acc['enhanced']['multiplicity']['sum_w2'],
    enh_dpt_sumw   = acc['enhanced']['delta_pt_rel']['sum_w'],
    enh_dpt_sumw2  = acc['enhanced']['delta_pt_rel']['sum_w2'],
    enh_ds_sumw    = acc['enhanced']['delta_s']['sum_w'],
    enh_ds_sumw2   = acc['enhanced']['delta_s']['sum_w2'],
)

print(f"Saved: {out_name}")
for s in SCENARIO_LIST:
    for obs in OBS_LIST:
        print(f"  {s}/{obs}: {n_events[s][obs]} events, "
              f"total_w={total_w[s][obs]:.1f}")
if n_weight_spikes > 0:
    print(f"[WARN] Ignorados {n_weight_spikes} evento(s) com |w| > {MAX_ABS_WEIGHT:g} (DECISION-007)")