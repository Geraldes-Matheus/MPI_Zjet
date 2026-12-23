"""
ana_zjets_PRL_worker.py
Processes ONE HepMC file and saves binned accumulators for PRL figures.
Called by HTCondor with:
  python3 ana_zjets_PRL_worker.py <filepath> <mpi_label> <job_index>

PRL-style HS classification (Supp. Sec. 3.5):
  - For each jet, trace each constituent to its hard scattering
  - Weight by pT, dominant HS wins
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
from collections import defaultdict
from analysis.common.io.hepmc import get_max_abs_weight, read_event_weight

vector.register_awkward()

# =============================================================================
# ARGUMENTS
# =============================================================================
if len(sys.argv) != 4:
    print("Usage: python3 ana_zjets_PRL_worker.py <filepath> <on|off> <job_index>")
    sys.exit(1)

FILEPATH  = sys.argv[1]
MPI_LABEL = sys.argv[2]
JOB_IDX   = int(sys.argv[3])

if not os.path.isfile(FILEPATH):
    print(f"ERROR: file not found: {FILEPATH}")
    sys.exit(1)

print(f"Worker started | file: {FILEPATH} | MPI: {MPI_LABEL} | job: {JOB_IDX}")

if MPI_LABEL not in ("on", "off", "mix"):
    print(f"ERROR: label must be 'on', 'off' or 'mix', got: {MPI_LABEL}")
    sys.exit(1)

# =============================================================================
# KINEMATIC CUTS (identical to PRL analysis)
# =============================================================================
Z_MASS_WINDOW = (66.0, 116.0)
MUON_PT_MIN   = 27.0
MUON_ETA_MAX  = 2.5

CZ_CUT_TIGHT  = 2.0
CZ_CUT_LOOSE  = 15.0

JET_ETA_MAX   = 2.0

JET_R_FIG2 = 0.7
JET_R_FIG3 = 0.4

NEUTRINO_PIDS = {12, -12, 14, -14, 16, -16}
CHARGED_PIDS  = {11, -11, 13, -13, 211, -211, 321, -321, 2212, -2212,
                 3112, -3112, 3222, -3222, 3312, -3312, 3334, -3334}

# HS status codes
HS_IN_PRI = 21   # incoming hard process (primary)
HS_IN_MPI = 31   # incoming MPI

# =============================================================================
# JET AND AREA DEFINITIONS
# =============================================================================
area_def    = fj.AreaDefinition(fj.active_area_explicit_ghosts, fj.GhostedAreaSpec(5.0))
jet_def_r07 = fj.JetDefinition(fj.antikt_algorithm, JET_R_FIG2)
jet_def_r04 = fj.JetDefinition(fj.antikt_algorithm, JET_R_FIG3)
jet_def_rho = fj.JetDefinition(fj.kt_algorithm, 0.4)

selector_rho_base   = fj.SelectorAbsRapMax(4.0)
selector_excl_hard2 = ~fj.SelectorNHardest(2)

def calc_rho(pj_inputs):
    if not pj_inputs: return 0.0
    cs = fj.ClusterSequenceArea(pj_inputs, jet_def_rho, area_def)
    jets = (selector_rho_base * selector_excl_hard2)(cs.inclusive_jets())
    if not jets: return 0.0
    rhos = [j.pt() / j.area() for j in jets if j.area() > 0]
    return float(np.median(rhos)) if rhos else 0.0

# =============================================================================
# HS CLASSIFICATION HELPERS (PRL-style)
# =============================================================================
def trace_to_hs(particle, max_depth=500):
    """
    Sobe a cadeia de produção via BFS até achar status 21 ou 31.
    Retorna barcode do parton HS, ou -1.
    """
    if particle is None:
        return -1

    queue = [particle]
    visited = set()
    depth = 0

    while queue and depth < max_depth:
        next_queue = []
        for current in queue:
            if current.id in visited:
                continue
            visited.add(current.id)

            st = abs(current.status)
            if st in (HS_IN_PRI, HS_IN_MPI):
                return current.id

            vtx = current.production_vertex
            if vtx is None or len(vtx.particles_in) == 0:
                continue
            for m in vtx.particles_in:
                if m.id not in visited:
                    next_queue.append(m)

        queue = next_queue
        depth += 1

    return -1


def find_jet_hs_momentum_weighted(jet, id_map, parton_cache):
    """
    PRL-style: para cada constituinte, trace ao HS, soma pT por HS.
    Retorna o HS dominante (barcode) ou -1.

    jet: FastJet PseudoJet com user_index() = barcode do GenParticle
    parton_cache: dict {barcode: hs_barcode} memoizado
    """
    hs_pt = defaultdict(float)

    for c in jet.constituents():
        gen_id = c.user_index()
        if gen_id < 0:
            continue
        if gen_id in parton_cache:
            hs_id = parton_cache[gen_id]
        else:
            gen_p = id_map.get(gen_id)
            hs_id = trace_to_hs(gen_p)
            parton_cache[gen_id] = hs_id

        if hs_id > 0:
            hs_pt[hs_id] += c.pt()

    if not hs_pt:
        return -1
    return max(hs_pt.items(), key=lambda x: x[1])[0]


def find_z_hs(event, muon_ids):
    """HS do Z: sobe dos múons finais até status 21/31."""
    muon_set = set(muon_ids)
    for p in event.particles:
        if p.id in muon_set:
            return trace_to_hs(p)
    return -1


# =============================================================================
# BINNING
# =============================================================================
BINS_PTZ  = np.linspace(0, 35, 36)
BINS_PTJ  = np.arange(0, 61, 1)
BINS_DPHI = np.linspace(0, np.pi, 21)
PT_MIN_CUM_GRID = np.logspace(np.log10(2), np.log10(60), 100)

# =============================================================================
# ACCUMULATORS
# =============================================================================
n_ptz, n_ptj, n_dphi = len(BINS_PTZ)-1, len(BINS_PTJ)-1, len(BINS_DPHI)-1
n_cum = len(PT_MIN_CUM_GRID)

fig2_sumw, fig2_sumw2, fig2_sumwpT, fig2_sumwpT2 = (
    np.zeros(n_ptz), np.zeros(n_ptz), np.zeros(n_ptz), np.zeros(n_ptz)
)

fig3_sumw, fig3_sumw2 = np.zeros(n_ptj), np.zeros(n_ptj)
fig4_sumw, fig4_sumw2 = np.zeros(n_ptj), np.zeros(n_ptj)
fig4_ally_sumw, fig4_ally_sumw2 = np.zeros(n_ptj), np.zeros(n_ptj)

fig3_cum_sumw, fig3_cum_sumw2 = np.zeros(n_cum), np.zeros(n_cum)
fig4_cum_sumw, fig4_cum_sumw2 = np.zeros(n_cum), np.zeros(n_cum)
fig4_ally_cum_sumw, fig4_ally_cum_sumw2 = np.zeros(n_cum), np.zeros(n_cum)

fig5_sumw, fig5_sumw2 = np.zeros(n_dphi), np.zeros(n_dphi)
fig5_highpt_sumw, fig5_highpt_sumw2 = np.zeros(n_dphi), np.zeros(n_dphi)

norm_fig3 = 0.0
norm_fig4 = 0.0

N_CLS = 5  # 0 unused, 1=1HS, 2=2HS[mesmo], 3=2HS[rest], 4=3HS
fig5_cls_sumw         = np.zeros((N_CLS, n_dphi))
fig5_cls_sumw2        = np.zeros((N_CLS, n_dphi))
fig5_cls_sumw_highpt  = np.zeros((N_CLS, n_dphi))
fig5_cls_sumw2_highpt = np.zeros((N_CLS, n_dphi))

debug_counts = {
    'events_total': 0,
    'events_zsel': 0,
    'events_tight': 0,
    'events_2trkjets': 0,
    'events_passed_cuts': 0,
    'cls_0_unclassified': 0,
    'cls_1_1HS': 0,
    'cls_2_2HS_same': 0,
    'cls_3_2HS_rest': 0,
    'cls_4_3HS': 0,
    'z_hs_not_found': 0,
    'jet1_hs_not_found': 0,
    'jet2_hs_not_found': 0,
}

# =============================================================================
# EVENT LOOP
# =============================================================================
MAX_ABS_WEIGHT = get_max_abs_weight()
n_weight_spikes = 0

with pyhepmc.open(FILEPATH) as f:
    for event in f:
        debug_counts['events_total'] += 1
        w, ok = read_event_weight(event, MAX_ABS_WEIGHT)
        if not ok:
            n_weight_spikes += 1
            continue

        # --- Muon selection ---
        muons = []
        for p in event.particles:
            if p.status == 1 and abs(p.pid) == 13:
                v = vector.obj(px=p.momentum.px, py=p.momentum.py,
                               pz=p.momentum.pz, E=p.momentum.e)
                if v.pt > MUON_PT_MIN and abs(v.eta) < MUON_ETA_MAX:
                    muons.append({'vec': v, 'pid': p.pid, 'id': p.id})

        if len(muons) < 2:
            continue
        muons.sort(key=lambda x: x['vec'].pt, reverse=True)
        m1, m2 = muons[0], muons[1]
        if m1['pid'] + m2['pid'] != 0:
            continue

        z_vec = m1['vec'] + m2['vec']
        if not (Z_MASS_WINDOW[0] < z_vec.mass < Z_MASS_WINDOW[1]):
            continue

        debug_counts['events_zsel'] += 1

        z_ids = {m1['id'], m2['id']}
        pTZ = z_vec.pt

        # --- Particle lists ---
        pj_all = []
        pj_charged = []

        for p in event.particles:
            if p.status == 1 and p.id not in z_ids and abs(p.pid) not in NEUTRINO_PIDS:
                pj_all.append(fj.PseudoJet(p.momentum.px, p.momentum.py,
                                           p.momentum.pz, p.momentum.e))

                v = vector.obj(px=p.momentum.px, py=p.momentum.py, pz=p.momentum.pz, E=p.momentum.e)
                if abs(p.pid) in CHARGED_PIDS and v.pt > 0.5 and abs(v.eta) < 2.4:
                    pj = fj.PseudoJet(p.momentum.px, p.momentum.py,
                                      p.momentum.pz, p.momentum.e)
                    pj.set_user_index(p.id)   # para o matching PRL-style
                    pj_charged.append(pj)

        rho = calc_rho(pj_all)

        # --- Fig 2 ---
        lead_pt_corr = 0.0
        if pj_all:
            cs_r07 = fj.ClusterSequenceArea(pj_all, jet_def_r07, area_def)
            jets_r07 = sorted(cs_r07.inclusive_jets(), key=lambda j: j.pt(), reverse=True)
            if jets_r07:
                lead_pt_corr = max(0.0, jets_r07[0].pt() - rho * jets_r07[0].area())

        idx_z = np.searchsorted(BINS_PTZ, pTZ, side='right') - 1
        if 0 <= idx_z < n_ptz:
            fig2_sumw[idx_z]    += w
            fig2_sumw2[idx_z]   += w * w
            fig2_sumwpT[idx_z]  += w * lead_pt_corr
            fig2_sumwpT2[idx_z] += w * lead_pt_corr**2

        # --- Fig 3 & Fig 4 ---
        if pTZ < CZ_CUT_LOOSE:
            norm_fig4 += w
            if pTZ < CZ_CUT_TIGHT:
                debug_counts['events_tight'] += 1
                norm_fig3 += w

            if pj_all:
                cs_r04 = fj.ClusterSequenceArea(pj_all, jet_def_r04, area_def)
                jets_r04_all = sorted(cs_r04.inclusive_jets(), key=lambda j: j.pt(), reverse=True)
                jets_r04 = [j for j in jets_r04_all if abs(j.rap()) < JET_ETA_MAX]

                pts_y = np.array([max(0.0, j.pt() - rho * j.area()) for j in jets_r04], dtype=float)
                pts_ally = np.array([max(0.0, j.pt() - rho * j.area()) for j in jets_r04_all], dtype=float)

                if pts_y.size:
                    n_ev_y = (pts_y[None, :] >= PT_MIN_CUM_GRID[:, None]).sum(axis=1).astype(float)
                    fig4_cum_sumw  += w * n_ev_y
                    fig4_cum_sumw2 += (w * n_ev_y) ** 2
                    if pTZ < CZ_CUT_TIGHT:
                        fig3_cum_sumw  += w * n_ev_y
                        fig3_cum_sumw2 += (w * n_ev_y) ** 2
                if pts_ally.size:
                    n_ev_ally = (pts_ally[None, :] >= PT_MIN_CUM_GRID[:, None]).sum(axis=1).astype(float)
                    fig4_ally_cum_sumw  += w * n_ev_ally
                    fig4_ally_cum_sumw2 += (w * n_ev_ally) ** 2

                for pt_corr in pts_y:
                    idx_j = np.searchsorted(BINS_PTJ, pt_corr, side='right') - 1
                    if 0 <= idx_j < n_ptj:
                        fig4_sumw[idx_j]  += w
                        fig4_sumw2[idx_j] += w * w
                        if pTZ < CZ_CUT_TIGHT:
                            fig3_sumw[idx_j]  += w
                            fig3_sumw2[idx_j] += w * w
                for pt_corr in pts_ally:
                    idx_j = np.searchsorted(BINS_PTJ, pt_corr, side='right') - 1
                    if 0 <= idx_j < n_ptj:
                        fig4_ally_sumw[idx_j]  += w
                        fig4_ally_sumw2[idx_j] += w * w

            # --- Fig 5: track-jets + HS classification ---
            if pTZ < CZ_CUT_TIGHT:
                if len(pj_charged) > 0:
                    cs_trk = fj.ClusterSequence(pj_charged, jet_def_r04)
                    jets_trk = sorted(cs_trk.inclusive_jets(),
                                      key=lambda j: j.pt(), reverse=True)

                    if len(jets_trk) >= 2:
                        debug_counts['events_2trkjets'] += 1
                        pt1, pt2 = jets_trk[0].pt(), jets_trk[1].pt()
                        dphi = abs(jets_trk[0].delta_phi_to(jets_trk[1]))
                        idx_phi = np.searchsorted(BINS_DPHI, dphi, side='right') - 1

                        if 0 <= idx_phi < n_dphi:
                            passed_low = (np.sqrt(pt1 * pt2) > (9.0 * 0.65) and
                                          pt2 > 0.6 * pt1)
                            passed_high = (pt2 > 15.0)

                            if passed_low:
                                fig5_sumw[idx_phi]  += w
                                fig5_sumw2[idx_phi] += w * w
                            if passed_high:
                                fig5_highpt_sumw[idx_phi]  += w
                                fig5_highpt_sumw2[idx_phi] += w * w

                            # --- PRL HS classification (independente entre low e highpt) ---
                            if passed_low or passed_high:
                                if passed_low:
                                    debug_counts['events_passed_cuts'] += 1

                                z_hs = find_z_hs(event, z_ids)
                                if z_hs < 0:
                                    debug_counts['z_hs_not_found'] += 1

                                id_map = {p.id: p for p in event.particles}
                                parton_cache = {}
                                hs1 = find_jet_hs_momentum_weighted(
                                    jets_trk[0], id_map, parton_cache)
                                hs2 = find_jet_hs_momentum_weighted(
                                    jets_trk[1], id_map, parton_cache)

                                if hs1 < 0:
                                    debug_counts['jet1_hs_not_found'] += 1
                                if hs2 < 0:
                                    debug_counts['jet2_hs_not_found'] += 1

                                cls = 0
                                if z_hs > 0 and hs1 > 0 and hs2 > 0:
                                    if hs1 == z_hs and hs2 == z_hs:
                                        cls = 1
                                    elif hs1 == hs2 and hs1 != z_hs:
                                        cls = 2
                                    elif hs1 != hs2 and (hs1 == z_hs or hs2 == z_hs):
                                        cls = 3
                                    elif hs1 != hs2 and hs1 != z_hs and hs2 != z_hs:
                                        cls = 4

                                if passed_low:
                                    if cls == 0:
                                        debug_counts['cls_0_unclassified'] += 1
                                    elif cls == 1:
                                        debug_counts['cls_1_1HS'] += 1
                                    elif cls == 2:
                                        debug_counts['cls_2_2HS_same'] += 1
                                    elif cls == 3:
                                        debug_counts['cls_3_2HS_rest'] += 1
                                    elif cls == 4:
                                        debug_counts['cls_4_3HS'] += 1

                                if 1 <= cls <= 4:
                                    if passed_low:
                                        fig5_cls_sumw[cls, idx_phi]  += w
                                        fig5_cls_sumw2[cls, idx_phi] += w * w
                                    if passed_high:
                                        fig5_cls_sumw_highpt[cls, idx_phi]  += w
                                        fig5_cls_sumw2_highpt[cls, idx_phi] += w * w

# =============================================================================
# SAVE
# =============================================================================
out_name = f"partial_prl_{MPI_LABEL}_{JOB_IDX}.npz"

debug_arr  = np.array([debug_counts[k] for k in sorted(debug_counts.keys())],
                      dtype=np.int64)
debug_keys = np.array(sorted(debug_counts.keys()))

np.savez(
    out_name,
    bins_ptz = BINS_PTZ,
    bins_ptj = BINS_PTJ,
    bins_dphi = BINS_DPHI,
    pt_min_cum_grid = PT_MIN_CUM_GRID,
    fig2_sumw = fig2_sumw, fig2_sumw2 = fig2_sumw2, fig2_sumwpT = fig2_sumwpT, fig2_sumwpT2 = fig2_sumwpT2,
    fig3_sumw = fig3_sumw, fig3_sumw2 = fig3_sumw2, norm_fig3 = np.array([norm_fig3]),
    fig4_sumw = fig4_sumw, fig4_sumw2 = fig4_sumw2, norm_fig4 = np.array([norm_fig4]),
    fig4_ally_sumw = fig4_ally_sumw, fig4_ally_sumw2 = fig4_ally_sumw2,
    fig3_cum_sumw = fig3_cum_sumw, fig3_cum_sumw2 = fig3_cum_sumw2,
    fig4_cum_sumw = fig4_cum_sumw, fig4_cum_sumw2 = fig4_cum_sumw2,
    fig4_ally_cum_sumw = fig4_ally_cum_sumw, fig4_ally_cum_sumw2 = fig4_ally_cum_sumw2,
    fig5_sumw = fig5_sumw, fig5_sumw2 = fig5_sumw2,
    fig5_highpt_sumw = fig5_highpt_sumw, fig5_highpt_sumw2 = fig5_highpt_sumw2,
    fig5_cls_sumw = fig5_cls_sumw, fig5_cls_sumw2 = fig5_cls_sumw2,
    fig5_cls_sumw_highpt = fig5_cls_sumw_highpt,
    fig5_cls_sumw2_highpt = fig5_cls_sumw2_highpt,
    debug_arr = debug_arr, debug_keys = debug_keys,
)

print(f"Saved: {out_name}  ({os.path.getsize(out_name):,} bytes)")
print("--- Debug summary ---")
for k in sorted(debug_counts.keys()):
    print(f"  {k:>25s}: {debug_counts[k]}")
if n_weight_spikes > 0:
    print(f"[WARN] Ignorados {n_weight_spikes} evento(s) com |w| > {MAX_ABS_WEIGHT:g} (DECISION-007)")