"""Funções puras de cálculo dos observáveis cinemáticos de DPS/MPI."""

from __future__ import annotations

import math
from typing import Optional


def delta_phi_abs(phi1: float, phi2: float) -> float:
    """Retorna |Delta phi| dobrado no intervalo [0, pi]."""
    return abs((phi1 - phi2 + math.pi) % (2.0 * math.pi) - math.pi)


def delta_pt_rel(j1_px: float, j1_py: float, j2_px: float, j2_py: float) -> float:
    """Desbalanço relativo de pT entre dois jatos: |pT1 + pT2| / (|pT1| + |pT2|)."""
    pt1 = math.hypot(j1_px, j1_py)
    pt2 = math.hypot(j2_px, j2_py)
    denom = pt1 + pt2
    if denom <= 0.0:
        return 0.0
    return math.hypot(j1_px + j2_px, j1_py + j2_py) / denom


def delta_s(
    z_px: float,
    z_py: float,
    jj_px: float,
    jj_py: float,
    min_denom: float = 1e-9,
) -> Optional[float]:
    """Ângulo azimutal Delta S(Z, dijet) em [0, pi]; None se pT(Z)*pT(jj) <= min_denom."""
    ptz = math.hypot(z_px, z_py)
    ptjj = math.hypot(jj_px, jj_py)
    denom = ptz * ptjj
    if denom <= min_denom:
        return None
    cos_val = (z_px * jj_px + z_py * jj_py) / denom
    cos_clamped = max(-1.0, min(1.0, cos_val))
    return math.acos(cos_clamped)
