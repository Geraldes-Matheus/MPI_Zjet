import os
import glob
import numpy as np
import pandas as pd
import pyhepmc
import fastjet as fj
import vector

vector.register_awkward()

# =============================================================================
# CONSTANTES E CONFIGURAÇÕES FÍSICAS (PRD e PRL)
# =============================================================================
Z_MASS_WINDOW = (60.0, 120.0)
MUON_PT_MIN   = 20.0
MUON_ETA_MAX  = 2.5

# Configurações PRD (R=0.5)
JET_PT_MIN_PRD  = 20.0
JET_ETA_MAX_PRD = 2.0
JET_R_PRD       = 0.5

# Configurações PRL (R=0.4, Charged-track jets)
JET_R_PRL       = 0.4
JET_ETA_MAX_PRL = 2.0
TRACK_PT_MIN    = 0.5
TRACK_ETA_MAX   = 2.4

CHARGED_STABLE_PIDS = {
    11, -11, 13, -13, 211, -211, 321, -321, 2212, -2212,
    3222, -3222, 3112, -3112, 3312, -3312, 3334, -3334,
}
NEUTRINO_PIDS = {12, -12, 14, -14, 16, -16}

def is_charged_stable(pid):
    return abs(pid) in CHARGED_STABLE_PIDS

# FastJet: Definições e cálculo de Rho (PRL)
area_def = fj.AreaDefinition(fj.active_area_explicit_ghosts, fj.GhostedAreaSpec(5.0))
jet_def_prd = fj.JetDefinition(fj.antikt_algorithm, JET_R_PRD)
jet_def_prl = fj.JetDefinition(fj.antikt_algorithm, JET_R_PRL)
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
# FUNÇÃO PRINCIPAL DE EXTRAÇÃO
# =============================================================================
def extract_features_for_dnn(file_path, label):
    print(f"Processando: {file_path}")
    events_data = []
    
    with pyhepmc.open(file_path) as f:
        for event in f:
            w = event.weights[0] if event.weights else 1.0
            
            # 1. Reconstrução do Bóson Z
            muon_cands = []
            for p in event.particles:
                if p.status == 1 and abs(p.pid) == 13:
                    v = vector.obj(px=p.momentum.px, py=p.momentum.py, pz=p.momentum.pz, E=p.momentum.e)
                    if v.pt > MUON_PT_MIN and abs(v.eta) < MUON_ETA_MAX:
                        muon_cands.append({'vec': v, 'pid': p.pid, 'id': p.id})
                        
            if len(muon_cands) < 2: continue
            muon_cands.sort(key=lambda x: x['vec'].pt, reverse=True)
            m1, m2 = muon_cands[0]['vec'], muon_cands[1]['vec']
            if muon_cands[0]['pid'] + muon_cands[1]['pid'] != 0: continue
            
            z_boson = m1 + m2
            if not (Z_MASS_WINDOW[0] <= z_boson.mass <= Z_MASS_WINDOW[1]): continue
            z_mu_ids = {muon_cands[0]['id'], muon_cands[1]['id']}

            # 2. Preparação das partículas para Clustering
            pj_prd = [] # Particles para PRD
            pj_prl = [] # Particles (Tracks) para PRL
            
            for p in event.particles:
                if p.status != 1 or p.id in z_mu_ids or abs(p.pid) in NEUTRINO_PIDS: 
                    continue
                if not is_charged_stable(p.pid): 
                    continue
                
                v_p = vector.obj(px=p.momentum.px, py=p.momentum.py, pz=p.momentum.pz, E=p.momentum.e)
                
                # Input PRD
                if abs(v_p.eta) < 2.0:
                    pj_prd.append(fj.PseudoJet(p.momentum.px, p.momentum.py, p.momentum.pz, p.momentum.e))
                
                # Input PRL (Charged-track jets)
                if v_p.pt >= TRACK_PT_MIN and abs(v_p.eta) <= TRACK_ETA_MAX:
                    pj_prl.append(fj.PseudoJet(p.momentum.px, p.momentum.py, p.momentum.pz, p.momentum.e))

            # 3. Clustering PRD
            cluster_prd = fj.ClusterSequence(pj_prd, jet_def_prd)
            jets_prd = sorted([j for j in cluster_prd.inclusive_jets(ptmin=JET_PT_MIN_PRD) if abs(j.eta()) < JET_ETA_MAX_PRD], key=lambda x: x.pt(), reverse=True)
            n_jets = len(jets_prd)
            
            # Inicializar o dicionário do evento com Tier 1 (variáveis base)
            event_dict = {
                'label': label,
                'weight': w,
                'pt_Z': z_boson.pt, 'eta_Z': z_boson.eta, 'phi_Z': z_boson.phi, 'mass_Z': z_boson.mass,
                'n_jets': n_jets,
                'pt_j1': jets_prd[0].pt() if n_jets > 0 else 0.0,
                'eta_j1': jets_prd[0].eta() if n_jets > 0 else 0.0,
                'phi_j1': jets_prd[0].phi() if n_jets > 0 else 0.0,
                'pt_j2': jets_prd[1].pt() if n_jets > 1 else 0.0,
                'eta_j2': jets_prd[1].eta() if n_jets > 1 else 0.0,
                'phi_j2': jets_prd[1].phi() if n_jets > 1 else 0.0,
                'pt_j3': jets_prd[2].pt() if n_jets > 2 else 0.0,
                'eta_j3': jets_prd[2].eta() if n_jets > 2 else 0.0,
                'phi_j3': jets_prd[2].phi() if n_jets > 2 else 0.0,
                'has_j2': 1 if n_jets >= 2 else 0,
                'has_j3': 1 if n_jets >= 3 else 0,
                'delta_pt_rel': np.nan, 'delta_S': np.nan, 'pt_dijet': np.nan, 'mass_jj': np.nan, 
                'eta_star_jj': np.nan, 'ratio_pt_j2_j1': np.nan, 'ratio_ptZ_ptj1': np.nan, 'delta_eta_Z_dijet': np.nan,
                'delta_phi_jj_prl': np.nan
            }

            # Observáveis Derivados PRD (Tier 0 e Tier 2)
            if n_jets >= 2:
                j1, j2 = jets_prd[0], jets_prd[1]
                v_j1 = vector.obj(px=j1.px(), py=j1.py(), pz=j1.pz(), E=j1.e())
                v_j2 = vector.obj(px=j2.px(), py=j2.py(), pz=j2.pz(), E=j2.e())
                v_dijet = v_j1 + v_j2
                
                # Delta pT rel
                event_dict['delta_pt_rel'] = v_dijet.pt / (v_j1.pt + v_j2.pt)
                
                # Delta S
                dot = z_boson.px * v_dijet.px + z_boson.py * v_dijet.py
                mag = z_boson.pt * v_dijet.pt
                if mag > 1.0:
                    event_dict['delta_S'] = np.arccos(np.clip(dot / mag, -1.0, 1.0))
                
                # Tier 2
                event_dict['pt_dijet'] = v_dijet.pt
                event_dict['mass_jj'] = v_dijet.mass
                event_dict['eta_star_jj'] = abs(v_j1.eta - v_j2.eta) / 2.0
                event_dict['ratio_pt_j2_j1'] = v_j2.pt / v_j1.pt
                event_dict['ratio_ptZ_ptj1'] = z_boson.pt / v_j1.pt
                event_dict['delta_eta_Z_dijet'] = abs(z_boson.eta - v_dijet.eta)

            elif n_jets == 1:
                event_dict['ratio_ptZ_ptj1'] = z_boson.pt / jets_prd[0].pt()

            # 4. Clustering PRL (High-Purity delta_phi_12)
            if pj_prl:
                rho = calc_rho(pj_prl)
                cs_prl = fj.ClusterSequenceArea(pj_prl, jet_def_prl, area_def)
                jets_prl = sorted([j for j in cs_prl.inclusive_jets() if abs(j.rap()) < JET_ETA_MAX_PRL], key=lambda j: j.pt(), reverse=True)
                
                if len(jets_prl) >= 2:
                    j1_prl, j2_prl = jets_prl[0], jets_prl[1]
                    pt1_corr = max(0.0, j1_prl.pt() - rho * j1_prl.area())
                    pt2_corr = max(0.0, j2_prl.pt() - rho * j2_prl.area())
                    
                    # Salva o valor de delta_phi (permitindo que a rede aprenda cortes adicionais)
                    if pt1_corr > 0 and pt2_corr > 0:
                        dphi = abs(j1_prl.phi() - j2_prl.phi())
                        event_dict['delta_phi_jj_prl'] = 2 * np.pi - dphi if dphi > np.pi else dphi

            events_data.append(event_dict)
            
    return pd.DataFrame(events_data)

# =============================================================================
# GERAÇÃO DO DATASET 
# =============================================================================
import sys
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import config.paths as cfg_paths

if __name__ == "__main__":
    _eos_base = cfg_paths.get_path("EOS_BASE") or ""
    _eos_user = cfg_paths.get_path("EOS_USER_BASE") or ""
    ap = argparse.ArgumentParser(description="Gera dataset Parquet para estudos de ML/DNN.")
    ap.add_argument(
        "--base-dir",
        default=os.path.join(_eos_base, "Data", "MC_MPI", "Pythia8", "prd") if _eos_base else "./prd",
    )
    ap.add_argument("--n-on", type=int, default=100)
    ap.add_argument("--n-off", type=int, default=100)
    ap.add_argument(
        "--output",
        default=os.path.join(_eos_user, "data", "DNN", "zjets_mpi_dataset.parquet")
        if _eos_user
        else "./zjets_mpi_dataset.parquet",
    )
    args = ap.parse_args()

    files_on = sorted(glob.glob(f"{args.base_dir}/on/*.hepmc.gz"))[: args.n_on]
    files_off = sorted(glob.glob(f"{args.base_dir}/off/*.hepmc.gz"))[: args.n_off]

    print(f"Arquivos ON selecionados: {len(files_on)}")
    print(f"Arquivos OFF selecionados: {len(files_off)}")

    df_on_list = [extract_features_for_dnn(f, 1) for f in files_on]
    df_off_list = [extract_features_for_dnn(f, 0) for f in files_off]

    df_final = pd.concat(df_on_list + df_off_list, ignore_index=True)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df_final.to_parquet(args.output, engine='pyarrow')

    print(f"\nParquet salvo com sucesso em: {args.output}")