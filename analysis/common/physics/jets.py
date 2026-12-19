"""Clusterização de jatos anti-kT e subtração de área (pedestal do underlying event)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np


def make_area_tools(
    R: float,
    ghost_maxrap: float = 3.0,
    rho_rapmax: float = 2.0,
    ghost_area: float = 0.01,
    bkg_R: float = 0.4,
) -> Dict[str, Any]:
    """Cria definições FastJet para clusterização anti-kT com subtração de área."""
    import fastjet as fj

    area_def = fj.AreaDefinition(
        fj.active_area_explicit_ghosts,
        fj.GhostedAreaSpec(ghost_maxrap, 1, ghost_area),
    )
    bge = fj.JetMedianBackgroundEstimator(
        fj.SelectorAbsRapMax(rho_rapmax),
        fj.JetDefinition(fj.kt_algorithm, bkg_R),
        area_def,
    )
    return {
        "jet_def": fj.JetDefinition(fj.antikt_algorithm, R),
        "area_def": area_def,
        "bge": bge,
        "sub": fj.Subtractor(bge),
    }


# Alias para compatibilidade com a interface anterior (jets_area.py)
make_tools = make_area_tools


def jets_subtracted(
    parts: Iterable[Any],
    tools: Dict[str, Any],
    ptmin_raw: float,
    use_rap: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Clusteriza e subtrai pedestal rho*area. Retorna (pT_sub, rap_ou_eta, rho)."""
    import fastjet as fj

    parts_list = list(parts)
    cs = fj.ClusterSequenceArea(parts_list, tools["jet_def"], tools["area_def"])
    raw = cs.inclusive_jets(ptmin_raw)
    tools["bge"].set_particles(parts_list)
    rho = float(tools["bge"].rho())
    subj = tools["sub"](raw)
    pts = np.array([j.pt() for j in subj], dtype=float)
    coords = np.array([j.rap() if use_rap else j.eta() for j in subj], dtype=float)
    return pts, coords, rho


def cluster_jets_pt_coord(
    parts: Iterable[Any],
    jet_r: float,
    pt_min: float,
    use_rap: bool = True,
    area_sub: bool = False,
    raw_margin: float = 5.0,
    tools: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Clusteriza PseudoJets retornando (pts, rap_ou_eta, rho).

    Quando `area_sub=False`, `rho` vale `0.0`.
    """
    import fastjet as fj

    parts_list = list(parts)
    if not parts_list:
        return np.array([], dtype=float), np.array([], dtype=float), 0.0

    if area_sub:
        active_tools = tools if tools is not None else make_area_tools(jet_r)
        ptmin_raw = max(float(pt_min) - float(raw_margin), 0.5)
        return jets_subtracted(parts_list, active_tools, ptmin_raw, use_rap=use_rap)

    jet_def = fj.JetDefinition(fj.antikt_algorithm, jet_r)
    jets = fj.ClusterSequence(parts_list, jet_def).inclusive_jets(float(pt_min))
    pts = np.array([j.pt() for j in jets], dtype=float)
    coords = np.array([j.rap() if use_rap else j.eta() for j in jets], dtype=float)
    return pts, coords, 0.0
