"""
ana_zjets_features_worker.py

Processa UM arquivo HepMC e salva DOIS outputs:
  (1) partial_prd_{mpi_label}_{job_index}.npz
      -- histogramas binados classicos do PRD (Kumar et al.), formato
         identico ao worker original, para nao quebrar o pipeline de
         merge/plots ja existente.
  (2) ntuple_features_{mpi_label}_{job_index}.npz
      -- ntuple por evento com TODAS as features necessarias para o
         treino da DNN (Tier 0-3 do plano de acao), incluindo objetos
         do PRD (Kumar et al., PRD 93,054019) e do PRL
         (Andersen et al., PRL 132,041901).

Chamado pelo HTCondor com:
  python3 ana_zjets_features_worker.py <filepath> <mpi_label> <job_index>

  <filepath>  : caminho completo para o arquivo .hepmc (ou .hepmc.gz)
  <mpi_label> : "on" ou "off"
  <job_index> : inteiro, usado no nome dos arquivos de saida
"""

import sys
import os
import pyhepmc
import fastjet as fj
import vector
import numpy as np

vector.register_awkward()

# =============================================================================
# ARGUMENTS
# =============================================================================
if len(sys.argv) != 4:
    print("Usage: python3 ana_zjets_features_worker.py <filepath> <on|off> <job_index>")
    sys.exit(1)

FILEPATH  = sys.argv[1]
MPI_LABEL = sys.argv[2]   # "on" or "off"
JOB_IDX   = int(sys.argv[3])

if not os.path.isfile(FILEPATH):
    print(f"ERROR: file not found: {FILEPATH}")
    sys.exit(1)

if MPI_LABEL not in ("on", "off"):
    print(f"ERROR: mpi_label must be 'on' or 'off', got: {MPI_LABEL}")
    sys.exit(1)

LABEL = 1 if MPI_LABEL == "on" else 0   # rotulo de treino da DNN

print(f"Worker started | file: {FILEPATH} | MPI: {MPI_LABEL} | job: {JOB_IDX}")

# =============================================================================
# CONFIGURATION -- PRD 93,054019 (Kumar et al.) and PRL 132,041901
# (Andersen et al.)
# =============================================================================

# --- Muon / Z gate (LARGEST common window -- PRD cuts, looser than PRL) ---
# Guarda-se p_T/eta crus de cada muon no ntuple para permitir filtrar
# offline tanto a regiao do PRD (pT_mu>20, 60<M<120) quanto a regiao
# do PRL (pT_mu>27, 66<M<116) sem reprocessar o HepMC.
GATE_MUON_PT_MIN  = 20.0            # GeV/c -- PRD, mais largo que PRL (27)
GATE_MUON_ETA_MAX = 2.5
GATE_Z_MASS_WINDOW = (60.0, 120.0)  # GeV/c^2 -- PRD, engloba a janela do PRL

# Janelas de referencia (usadas so para computar flags de conveniencia)
PRL_MUON_PT_MIN    = 27.0
PRL_Z_MASS_WINDOW  = (66.0, 116.0)

# --- PRD jets: charged particles, |eta|<2, anti-kt R=0.5 ---
PRD_JET_PT_MIN  = 20.0
PRD_JET_ETA_MAX = 2.0
PRD_JET_R       = 0.5

# --- MPI-enhanced cut (PRD) ---
Z_PT_CUT_ENHANCED = 10.0            # GeV/c

# --- PRL jets ---
PRL_JET_R_FIG2   = 0.7   # Fig 2: todas as particulas
PRL_JET_R_FIG3   = 0.4   # Fig 3 e Fig 5: charged-track jets
PRL_JET_ETA_MAX  = 2.0   # |y_j| < 2 (rapidez, para os track jets)

PRL_TRACK_PT_MIN  = 0.5  # GeV
PRL_TRACK_ETA_MAX = 2.4

# Fig 5: cortes de produto e razao para selecao do dijato
PRL_F_CHG       = 0.65
PRL_PRODUCT_CUT = 9.0 * PRL_F_CHG    # ~5.85 GeV
PRL_RATIO_CUT   = 0.6                # pT2 > 0.6*pT1

# --- Particulas ---
NEUTRINO_PIDS = {12, -12, 14, -14, 16, -16}

CHARGED_STABLE_PIDS = {
    11, -11,          # e+/e-
    13, -13,          # mu+/mu- (nao-Z)
    211, -211,        # pi+/pi-
    321, -321,        # K+/K-
    2212, -2212,      # p/pbar
    3222, -3222,      # Sigma+/Sigma-
    3112, -3112,      # Sigma-/Sigma+
    3312, -3312,      # Xi-/Xi+
    3334, -3334,      # Omega-/Omega+
}

def is_charged_stable(pid):
    return abs(pid) in CHARGED_STABLE_PIDS

def abs_delta_phi(phi1, phi2):
    """|Dphi| dobrado em [0, pi], igual ao script de referencia do PRL."""
    dphi = abs(phi1 - phi2)
    if dphi > np.pi:
        dphi = 2 * np.pi - dphi
    return dphi

def signed_delta_phi(phi1, phi2):
    """Dphi assinado, dobrado em [-pi, pi] -- usado nas features Tier 1/2."""
    dphi = phi1 - phi2
    while dphi > np.pi:
        dphi -= 2 * np.pi
    while dphi < -np.pi:
        dphi += 2 * np.pi
    return dphi


# =============================================================================
# JET / AREA DEFINITIONS
# =============================================================================
area_def = fj.AreaDefinition(fj.active_area_explicit_ghosts,
                              fj.GhostedAreaSpec(5.0))

jet_def_prd  = fj.JetDefinition(fj.antikt_algorithm, PRD_JET_R)       # R=0.5
jet_def_r07  = fj.JetDefinition(fj.antikt_algorithm, PRL_JET_R_FIG2)  # R=0.7
jet_def_r04  = fj.JetDefinition(fj.antikt_algorithm, PRL_JET_R_FIG3)  # R=0.4
jet_def_rho  = fj.JetDefinition(fj.kt_algorithm, 0.4)                 # p/ rho

# rho: |y|<4, excluindo os 2 jatos mais duros (evita que o proprio sinal
# contamine a estimativa de background, igual ao script de referencia)
selector_rho_base   = fj.SelectorAbsRapMax(4.0)
selector_excl_hard2 = ~fj.SelectorNHardest(2)

def calc_rho(pj_inputs):
    """Estima rho (mediana pT/area), excluindo os 2 jatos mais duros."""
    if not pj_inputs:
        return 0.0
    cs   = fj.ClusterSequenceArea(pj_inputs, jet_def_rho, area_def)
    jets = (selector_rho_base * selector_excl_hard2)(cs.inclusive_jets())
    if not jets:
        return 0.0
    rhos = [j.pt() / j.area() for j in jets if j.area() > 0]
    return float(np.median(rhos)) if rhos else 0.0


# =============================================================================
# BINS PRD -- (identico ao worker original; nao alterar sem atualizar
# tambem o script de merge)
# =============================================================================
BINS = {
    'multiplicity': np.arange(-0.5, 6.5, 1),
    'delta_pt_rel': np.linspace(0, 1, 11),
    'delta_s':      np.linspace(0, np.pi, 11),
}
OBS_LIST      = ['multiplicity', 'delta_pt_rel', 'delta_s']
SCENARIO_LIST = ['inclusive', 'enhanced']

def make_acc():
    acc = {}
    for scenario in SCENARIO_LIST:
        acc[scenario] = {}
        for obs in OBS_LIST:
            n = len(BINS[obs]) - 1
            acc[scenario][obs] = {'sum_w': np.zeros(n), 'sum_w2': np.zeros(n)}
    return acc

acc      = make_acc()
total_w  = {s: {obs: 0.0 for obs in OBS_LIST} for s in SCENARIO_LIST}
n_events = {s: {obs: 0   for obs in OBS_LIST} for s in SCENARIO_LIST}

# =============================================================================
# NTUPLE -- lista de features (Tier 0-3 do plano de acao)
# =============================================================================
FEATURE_NAMES = [
    # --- Z e muons (raw, para filtragem offline de regiao PRD/PRL) ---
    'pt_Z', 'eta_Z', 'phi_Z', 'mass_Z',
    'pt_mu1', 'eta_mu1', 'phi_mu1',
    'pt_mu2', 'eta_mu2', 'phi_mu2',
    'passes_prl_muon_pt', 'passes_prl_mass_window',   # flags de conveniencia

    # --- Tier 0: observaveis derivados classicos (PRD) ---
    'n_jets_prd',
    'delta_pt_rel',        # Eq. 4 PRD
    'delta_s',             # Eq. 5 PRD  (-1 se nao definido, mag<=1 GeV)
    'delta_phi_j1_j2_prd',

    # --- Tier 1: cinematica dos jatos PRD (ate 3 jatos, zero-padded) ---
    'pt_j1_prd', 'eta_j1_prd', 'phi_j1_prd',
    'pt_j2_prd', 'eta_j2_prd', 'phi_j2_prd',
    'pt_j3_prd', 'eta_j3_prd', 'phi_j3_prd',
    'has_j2_prd', 'has_j3_prd',

    # --- Tier 2: cinematica derivada adicional (PRD jets) ---
    'pt_dijet_prd', 'mass_jj_prd', 'eta_star_jj_prd',
    'ratio_pt_j2_j1_prd', 'ratio_ptZ_ptj1_prd', 'delta_eta_Z_dijet_prd',

    # --- PRL Fig. 2: jato lider (R=0.7, todas particulas, corrigido por rho) ---
    'rho_event',
    'pt_lead_jet_r07_corr',
    'has_lead_jet_r07',

    # --- PRL Fig. 3/5: charged-track jets (R=0.4, corrigidos por rho) ---
    'n_trackjets',
    'pt_tj1_corr', 'eta_tj1', 'phi_tj1',
    'pt_tj2_corr', 'eta_tj2', 'phi_tj2',
    'has_tj2',
    'delta_phi_12_trackjets',          # -99 se has_tj2==0
    'passes_fig5_product_cut',
    'passes_fig5_ratio_cut',

    # --- Tier 3 (SOMENTE para estudo de ablacao -- NAO usar no modelo
    #     principal; ver Secao 1 e 6.4 do plano de acao) ---
    'abl_n_charged_total',
    'abl_scalar_sum_pt_total',

    # --- bookkeeping ---
    'weight', 'label',
]

ntuple_rows = []


# =============================================================================
# EVENT LOOP
# =============================================================================
with pyhepmc.open(FILEPATH) as f:
    for event in f:
        w = event.weights[0] if event.weights else 1.0

        # ---------------------------------------------------------------
        # Selecao de muons / Z -- gate largo (PRD), flags PRL calculadas
        # a partir dos valores crus armazenados no ntuple
        # ---------------------------------------------------------------
        muon_cands = []
        for p in event.particles:
            if p.status == 1 and abs(p.pid) == 13:
                v = vector.obj(px=p.momentum.px, py=p.momentum.py,
                               pz=p.momentum.pz, E=p.momentum.e)
                if v.pt > GATE_MUON_PT_MIN and abs(v.eta) < GATE_MUON_ETA_MAX:
                    muon_cands.append({'vec': v, 'pid': p.pid, 'id': p.id})

        if len(muon_cands) != 2:
            continue
        if muon_cands[0]['pid'] + muon_cands[1]['pid'] != 0:
            continue

        muon_cands.sort(key=lambda x: x['vec'].pt, reverse=True)
        m1, m2   = muon_cands[0]['vec'], muon_cands[1]['vec']
        z_mu_ids = {muon_cands[0]['id'], muon_cands[1]['id']}
        z_boson  = m1 + m2

        if not (GATE_Z_MASS_WINDOW[0] <= z_boson.mass <= GATE_Z_MASS_WINDOW[1]):
            continue

        passes_prl_muon_pt = float(m1.pt > PRL_MUON_PT_MIN and m2.pt > PRL_MUON_PT_MIN)
        passes_prl_mass    = float(PRL_Z_MASS_WINDOW[0] <= z_boson.mass <= PRL_Z_MASS_WINDOW[1])

        # ---------------------------------------------------------------
        # Um unico loop sobre as particulas do evento constroi os TRES
        # conjuntos de inputs de clustering necessarios (PRD, PRL Fig2,
        # PRL Fig3/5), alem dos contadores de atividade global (Tier 3).
        # ---------------------------------------------------------------
        pj_prd_charged  = []   # PRD: carregadas, |eta|<2 (pT cut aplicado no clustering)
        pj_all_r07      = []   # PRL Fig2: todas as particulas (exceto Z, neutrinos)
        pj_tracks_r04   = []   # PRL Fig3/5: carregadas, pT>0.5, |eta|<2.4

        n_charged_total       = 0
        scalar_sum_pt_total   = 0.0

        for p in event.particles:
            if p.status != 1 or p.id in z_mu_ids:
                continue

            is_neutrino = abs(p.pid) in NEUTRINO_PIDS
            vp = vector.obj(px=p.momentum.px, py=p.momentum.py,
                            pz=p.momentum.pz, E=p.momentum.e)
            pj = fj.PseudoJet(p.momentum.px, p.momentum.py,
                               p.momentum.pz, p.momentum.e)

            # --- PRL Fig2 input: todas as particulas estaveis exceto neutrinos ---
            if not is_neutrino:
                pj_all_r07.append(pj)

            # --- Tier 3 (ablacao): atividade carregada global, sem corte de eta ---
            if is_charged_stable(p.pid):
                n_charged_total     += 1
                scalar_sum_pt_total += vp.pt

            # --- PRD input: carregadas, |eta|<2 ---
            if is_charged_stable(p.pid) and abs(vp.eta) < 2.0:
                pj_prd_charged.append(pj)

            # --- PRL Fig3/5 input: carregadas, pT>0.5, |eta|<2.4 ---
            if (is_charged_stable(p.pid)
                    and vp.pt > PRL_TRACK_PT_MIN
                    and abs(vp.eta) < PRL_TRACK_ETA_MAX):
                pj_tracks_r04.append(pj)

        # ---------------------------------------------------------------
        # PRD jets (anti-kt R=0.5, pT>20, |eta|<2)
        # ---------------------------------------------------------------
        cluster_prd = fj.ClusterSequence(pj_prd_charged, jet_def_prd)
        jets_prd = sorted(
            [j for j in cluster_prd.inclusive_jets(ptmin=PRD_JET_PT_MIN)
             if abs(j.eta()) < PRD_JET_ETA_MAX],
            key=lambda x: x.pt(), reverse=True
        )

        # --- Observaveis PRD classicos (identico ao worker original) ---
        dpt, ds = None, None
        if len(jets_prd) >= 2:
            j1, j2   = jets_prd[0], jets_prd[1]
            dpt      = (np.sqrt((j1.px()+j2.px())**2 + (j1.py()+j2.py())**2)
                        / (j1.pt() + j2.pt()))
            dijet_px = j1.px() + j2.px()
            dijet_py = j1.py() + j2.py()
            mag      = z_boson.pt * np.sqrt(dijet_px**2 + dijet_py**2)
            if mag > 1.0:
                dot = z_boson.px * dijet_px + z_boson.py * dijet_py
                ds  = float(np.arccos(np.clip(dot / mag, -1.0, 1.0)))

        # --- Fill dos histogramas binados PRD (identico ao original) ---
        def fill(scenario):
            total_w[scenario]['multiplicity']  += w
            n_events[scenario]['multiplicity'] += 1
            idx = np.searchsorted(BINS['multiplicity'], len(jets_prd), side='right') - 1
            if 0 <= idx < len(BINS['multiplicity']) - 1:
                acc[scenario]['multiplicity']['sum_w'][idx]  += w
                acc[scenario]['multiplicity']['sum_w2'][idx] += w * w

            if dpt is not None:
                total_w[scenario]['delta_pt_rel']  += w
                n_events[scenario]['delta_pt_rel'] += 1
                idx = np.searchsorted(BINS['delta_pt_rel'], dpt, side='right') - 1
                if 0 <= idx < len(BINS['delta_pt_rel']) - 1:
                    acc[scenario]['delta_pt_rel']['sum_w'][idx]  += w
                    acc[scenario]['delta_pt_rel']['sum_w2'][idx] += w * w

            if ds is not None:
                total_w[scenario]['delta_s']  += w
                n_events[scenario]['delta_s'] += 1
                idx = np.searchsorted(BINS['delta_s'], ds, side='right') - 1
                if 0 <= idx < len(BINS['delta_s']) - 1:
                    acc[scenario]['delta_s']['sum_w'][idx]  += w
                    acc[scenario]['delta_s']['sum_w2'][idx] += w * w

        fill('inclusive')
        if z_boson.pt < Z_PT_CUT_ENHANCED:
            fill('enhanced')

        # ---------------------------------------------------------------
        # Features Tier 1-2 a partir dos jatos PRD (para o ntuple)
        # ---------------------------------------------------------------
        pt_j1_prd = eta_j1_prd = phi_j1_prd = 0.0
        pt_j2_prd = eta_j2_prd = phi_j2_prd = 0.0
        pt_j3_prd = eta_j3_prd = phi_j3_prd = 0.0
        has_j2_prd = has_j3_prd = 0.0

        dphi_j1_j2_prd = -99.0
        pt_dijet_prd = mass_jj_prd = eta_star_jj_prd = 0.0
        ratio_pt_j2_j1_prd = ratio_ptZ_ptj1_prd = delta_eta_Z_dijet_prd = 0.0

        if len(jets_prd) >= 1:
            j1 = jets_prd[0]
            pt_j1_prd, eta_j1_prd, phi_j1_prd = j1.pt(), j1.eta(), j1.phi()
            ratio_ptZ_ptj1_prd = z_boson.pt / pt_j1_prd if pt_j1_prd > 0 else 0.0

        if len(jets_prd) >= 2:
            j1, j2 = jets_prd[0], jets_prd[1]
            pt_j2_prd, eta_j2_prd, phi_j2_prd = j2.pt(), j2.eta(), j2.phi()
            has_j2_prd = 1.0

            dphi_j1_j2_prd = signed_delta_phi(phi_j1_prd, phi_j2_prd)

            v_j1 = vector.obj(px=j1.px(), py=j1.py(), pz=j1.pz(), E=j1.e())
            v_j2 = vector.obj(px=j2.px(), py=j2.py(), pz=j2.pz(), E=j2.e())
            dijet_vec = v_j1 + v_j2

            pt_dijet_prd            = dijet_vec.pt
            mass_jj_prd             = dijet_vec.mass
            eta_star_jj_prd         = abs(eta_j1_prd - eta_j2_prd) / 2.0
            ratio_pt_j2_j1_prd      = pt_j2_prd / pt_j1_prd if pt_j1_prd > 0 else 0.0
            delta_eta_Z_dijet_prd   = abs(z_boson.eta - dijet_vec.eta)

        if len(jets_prd) >= 3:
            j3 = jets_prd[2]
            pt_j3_prd, eta_j3_prd, phi_j3_prd = j3.pt(), j3.eta(), j3.phi()
            has_j3_prd = 1.0

        # ---------------------------------------------------------------
        # rho_all (particulas completas R=0.7 para Fig. 2) e
        # rho_chg (apenas tracos carregados R=0.4 para track-jets Fig. 3/5)
        # ---------------------------------------------------------------
        rho_event = calc_rho(pj_all_r07)
        rho_chg = calc_rho(pj_tracks_r04) if pj_tracks_r04 else 0.0

        # --- PRL Fig2: jato lider R=0.7, sem corte de eta (fiel ao original) ---
        pt_lead_jet_r07_corr = 0.0
        has_lead_jet_r07     = 0.0
        if pj_all_r07:
            cs_r07   = fj.ClusterSequenceArea(pj_all_r07, jet_def_r07, area_def)
            jets_r07 = sorted(cs_r07.inclusive_jets(), key=lambda j: j.pt(), reverse=True)
            if jets_r07:
                j = jets_r07[0]
                pt_lead_jet_r07_corr = max(0.0, j.pt() - rho_event * j.area())
                has_lead_jet_r07     = 1.0

        # --- PRL Fig3/5: charged-track jets R=0.4, |rap|<2, corrigidos por rho_chg ---
        n_trackjets = 0
        pt_tj1_corr = eta_tj1 = phi_tj1 = 0.0
        pt_tj2_corr = eta_tj2 = phi_tj2 = 0.0
        has_tj2 = 0.0
        dphi_12_trackjets = -99.0
        passes_fig5_product = 0.0
        passes_fig5_ratio   = 0.0

        if pj_tracks_r04:
            cs_r04   = fj.ClusterSequenceArea(pj_tracks_r04, jet_def_r04, area_def)
            jets_r04 = sorted(
                [j for j in cs_r04.inclusive_jets() if abs(j.rap()) < PRL_JET_ETA_MAX],
                key=lambda j: j.pt(), reverse=True
            )
            n_trackjets = len(jets_r04)

            if n_trackjets >= 1:
                j1t = jets_r04[0]
                pt_tj1_corr = max(0.0, j1t.pt() - rho_chg * j1t.area())
                eta_tj1, phi_tj1 = j1t.rap(), j1t.phi()

            if n_trackjets >= 2:
                j2t = jets_r04[1]
                pt_tj2_corr = max(0.0, j2t.pt() - rho_chg * j2t.area())
                eta_tj2, phi_tj2 = j2t.rap(), j2t.phi()
                has_tj2 = 1.0

                dphi_12_trackjets = abs_delta_phi(phi_tj1, phi_tj2)

                # Fig5: corte de produto e de razao (Andersen et al.)
                if np.sqrt(pt_tj1_corr * pt_tj2_corr) > PRL_PRODUCT_CUT:
                    passes_fig5_product = 1.0
                if pt_tj2_corr > PRL_RATIO_CUT * pt_tj1_corr:
                    passes_fig5_ratio = 1.0

        # ---------------------------------------------------------------
        # Monta a linha do ntuple
        # ---------------------------------------------------------------
        row = [
            z_boson.pt, z_boson.eta, z_boson.phi, z_boson.mass,
            m1.pt, m1.eta, m1.phi,
            m2.pt, m2.eta, m2.phi,
            passes_prl_muon_pt, passes_prl_mass,

            float(len(jets_prd)),
            dpt if dpt is not None else -1.0,
            ds if ds is not None else -1.0,
            dphi_j1_j2_prd,

            pt_j1_prd, eta_j1_prd, phi_j1_prd,
            pt_j2_prd, eta_j2_prd, phi_j2_prd,
            pt_j3_prd, eta_j3_prd, phi_j3_prd,
            has_j2_prd, has_j3_prd,

            pt_dijet_prd, mass_jj_prd, eta_star_jj_prd,
            ratio_pt_j2_j1_prd, ratio_ptZ_ptj1_prd, delta_eta_Z_dijet_prd,

            rho_event,
            pt_lead_jet_r07_corr,
            has_lead_jet_r07,

            float(n_trackjets),
            pt_tj1_corr, eta_tj1, phi_tj1,
            pt_tj2_corr, eta_tj2, phi_tj2,
            has_tj2,
            dphi_12_trackjets,
            passes_fig5_product,
            passes_fig5_ratio,

            float(n_charged_total),
            scalar_sum_pt_total,

            w, float(LABEL),
        ]
        ntuple_rows.append(row)


# =============================================================================
# SAVE OUTPUT (1) -- histogramas binados PRD, formato identico ao original
# =============================================================================
hist_name = f"partial_prd_{MPI_LABEL}_{JOB_IDX}.npz"
np.savez(
    hist_name,
    bins_multiplicity = BINS['multiplicity'],
    bins_delta_pt_rel = BINS['delta_pt_rel'],
    bins_delta_s      = BINS['delta_s'],

    total_w_inc_mult = np.array([total_w['inclusive']['multiplicity']]),
    total_w_inc_dpt  = np.array([total_w['inclusive']['delta_pt_rel']]),
    total_w_inc_ds   = np.array([total_w['inclusive']['delta_s']]),
    total_w_enh_mult = np.array([total_w['enhanced']['multiplicity']]),
    total_w_enh_dpt  = np.array([total_w['enhanced']['delta_pt_rel']]),
    total_w_enh_ds   = np.array([total_w['enhanced']['delta_s']]),

    inc_mult_sumw  = acc['inclusive']['multiplicity']['sum_w'],
    inc_mult_sumw2 = acc['inclusive']['multiplicity']['sum_w2'],
    inc_dpt_sumw   = acc['inclusive']['delta_pt_rel']['sum_w'],
    inc_dpt_sumw2  = acc['inclusive']['delta_pt_rel']['sum_w2'],
    inc_ds_sumw    = acc['inclusive']['delta_s']['sum_w'],
    inc_ds_sumw2   = acc['inclusive']['delta_s']['sum_w2'],

    enh_mult_sumw  = acc['enhanced']['multiplicity']['sum_w'],
    enh_mult_sumw2 = acc['enhanced']['multiplicity']['sum_w2'],
    enh_dpt_sumw   = acc['enhanced']['delta_pt_rel']['sum_w'],
    enh_dpt_sumw2  = acc['enhanced']['delta_pt_rel']['sum_w2'],
    enh_ds_sumw    = acc['enhanced']['delta_s']['sum_w'],
    enh_ds_sumw2   = acc['enhanced']['delta_s']['sum_w2'],
)
print(f"Saved: {hist_name}")

# =============================================================================
# SAVE OUTPUT (2) -- ntuple por evento para treino da DNN
# =============================================================================
ntuple_name = f"ntuple_features_{MPI_LABEL}_{JOB_IDX}.npz"
ntuple_arr  = np.array(ntuple_rows, dtype=np.float64)
np.savez(
    ntuple_name,
    features      = ntuple_arr,
    feature_names = np.array(FEATURE_NAMES),
)
print(f"Saved: {ntuple_name}  ({len(ntuple_rows)} events)")

# =============================================================================
# SUMMARY
# =============================================================================
for s in SCENARIO_LIST:
    for obs in OBS_LIST:
        print(f"  {s}/{obs}: {n_events[s][obs]} events, total_w={total_w[s][obs]:.1f}")

if len(ntuple_rows) > 0:
    idx_ntj    = FEATURE_NAMES.index('n_trackjets')
    idx_fig5p  = FEATURE_NAMES.index('passes_fig5_product_cut')
    idx_fig5r  = FEATURE_NAMES.index('passes_fig5_ratio_cut')
    idx_prlmu  = FEATURE_NAMES.index('passes_prl_muon_pt')
    idx_prlmz  = FEATURE_NAMES.index('passes_prl_mass_window')

    mean_ntj  = ntuple_arr[:, idx_ntj].mean()
    frac_fig5 = np.mean((ntuple_arr[:, idx_fig5p] > 0) & (ntuple_arr[:, idx_fig5r] > 0))
    frac_prl  = np.mean((ntuple_arr[:, idx_prlmu] > 0) & (ntuple_arr[:, idx_prlmz] > 0))

    print(f"  Media de track jets/evento: {mean_ntj:.2f}")
    print(f"  Fracao passando cortes Fig5 (produto+razao): {frac_fig5:.2%}")
    print(f"  Fracao passando regiao PRL (mu pT>27, 66<M<116): {frac_prl:.2%}")
