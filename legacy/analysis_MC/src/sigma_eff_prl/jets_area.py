"""
jets_area.py -- clusterizacao anti-kt COM subtracao de area (pedestal do underlying event).

Receita (a mesma do PRL, que usa subtracao de area):
   jatos: anti-kt R com areas ativas e fantasmas explicitos
   rho  : mediana de pT/area dos jatos kt (R=0.4) em |y| < rho_rapmax (JetMedianBackgroundEstimator)
   pT_sub = pT - rho*area      (fastjet.Subtractor)
USAR A MESMA RECEITA nos dois lados da Eq. 5 (Z ON/OFF e sigma_jet).

Uso:
    tools = make_tools(R=0.5)
    pts, etas = jets_subtracted(pseudojets, R, tools, ptmin_raw=10.0)   # pT_sub e eta de cada jato
"""
import numpy as np
import fastjet as fj


def make_tools(R, ghost_maxrap=3.0, rho_rapmax=2.0, ghost_area=0.01, bkg_R=0.4):
    area_def = fj.AreaDefinition(fj.active_area_explicit_ghosts, fj.GhostedAreaSpec(ghost_maxrap, 1, ghost_area))
    bge = fj.JetMedianBackgroundEstimator(fj.SelectorAbsRapMax(rho_rapmax),
                                          fj.JetDefinition(fj.kt_algorithm, bkg_R), area_def)
    return dict(jet_def=fj.JetDefinition(fj.antikt_algorithm, R), area_def=area_def,
                bge=bge, sub=fj.Subtractor(bge))


def jets_subtracted(parts, tools, ptmin_raw, use_rap=False):
    """parts: lista de PseudoJet. Retorna (pT_sub, eta (ou y se use_rap), rho). ptmin_raw: corte ANTES de subtrair
    (use ~ menor limiar - 5 GeV, senao jatos que sobem por flutuacao nao entram)."""
    cs = fj.ClusterSequenceArea(parts, tools["jet_def"], tools["area_def"])
    raw = cs.inclusive_jets(ptmin_raw)
    tools["bge"].set_particles(parts)
    rho = tools["bge"].rho()
    subj = tools["sub"](raw)
    return np.array([j.pt() for j in subj]), np.array([j.rap() if use_rap else j.eta() for j in subj]), rho
