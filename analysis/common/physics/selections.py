"""Definições explícitas de seleção física e helpers puros de Z->mumu e traços carregados."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

CHARGED_STABLE_PIDS = frozenset({11, 13, 211, 321, 2212, 3222, 3112, 3312, 3334})

# Tupla canônica de partícula de estado final: (id, pid, px, py, pz, e)
FinalParticle = Tuple[int, int, float, float, float, float]


@dataclass(frozen=True)
class SelectionConfig:
    """Configuração explícita e serializável de cortes físicos de uma campanha."""

    name: str
    muon_pt_min: float
    muon_eta_max: float
    mz_min: float
    mz_max: float
    exact_two_muons: bool
    jet_radius: float
    jet_pt_min: float
    jet_rapidity_max: float
    use_rapidity: bool
    area_sub: bool
    raw_margin: float
    track_pt_min: float
    track_eta_max: Optional[float]
    jet_multiplicity: Optional[str] = None  # "ge2", "eq2", "inclusive_jets", None
    ptz_cuts: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializa a seleção para registro em metadata.json."""
        return asdict(self)


PRD_2016_SELECTION = SelectionConfig(
    name="PRD_93_054019_2016",
    muon_pt_min=20.0,
    muon_eta_max=2.5,
    mz_min=60.0,
    mz_max=120.0,
    exact_two_muons=True,
    jet_radius=0.5,
    jet_pt_min=20.0,
    jet_rapidity_max=2.0,
    use_rapidity=False,
    area_sub=False,
    raw_margin=0.0,
    track_pt_min=0.0,
    track_eta_max=2.0,
    jet_multiplicity="ge2",
    ptz_cuts={"incl": math.inf, "cz10": 10.0},
)

PRL_2024_SELECTION = SelectionConfig(
    name="PRL_132_041901_2024",
    muon_pt_min=27.0,
    muon_eta_max=2.5,
    mz_min=66.0,
    mz_max=116.0,
    exact_two_muons=True,
    jet_radius=0.4,
    jet_pt_min=15.0,
    jet_rapidity_max=2.0,
    use_rapidity=True,
    area_sub=True,
    raw_margin=5.0,
    track_pt_min=0.5,
    track_eta_max=2.4,
    jet_multiplicity="inclusive_jets",
    ptz_cuts={"cz2": 2.0, "cz15": 15.0},
)


def select_z_dimuon(
    final_particles: Iterable[FinalParticle],
    pt_min: float,
    eta_max: float,
    mz_min: float,
    mz_max: float,
    exact_two: bool = True,
    inclusive_mass: bool = False,
) -> Optional[Dict[str, Any]]:
    """Seleciona candidato Z->mu+mu- a partir de partículas de estado final.

    Retorna None se o evento não passar os cortes ou um dicionário com
    `ptz`, `mass`, `px`, `py`, `pz`, `e`, `z_ids` e `muons`.
    """
    muons: List[Tuple[float, int, int, float, float, float, float]] = []
    for pid_id, pid, px, py, pz, e in final_particles:
        if abs(pid) != 13:
            continue
        pt = math.hypot(px, py)
        if pt <= pt_min:
            continue
        if abs(math.asinh(pz / pt)) >= eta_max:
            continue
        muons.append((pt, pid, pid_id, px, py, pz, e))

    if exact_two:
        if len(muons) != 2:
            return None
    elif len(muons) < 2:
        return None

    muons.sort(key=lambda m: m[0], reverse=True)
    m1, m2 = muons[0], muons[1]
    if m1[1] + m2[1] != 0:
        return None

    pxz = m1[3] + m2[3]
    pyz = m1[4] + m2[4]
    pzz = m1[5] + m2[5]
    ez = m1[6] + m2[6]
    m2z = ez * ez - pxz * pxz - pyz * pyz - pzz * pzz
    mass = math.sqrt(m2z) if m2z > 0.0 else 0.0

    in_window = (mz_min <= mass <= mz_max) if inclusive_mass else (mz_min < mass < mz_max)
    if not in_window:
        return None

    return {
        "ptz": math.hypot(pxz, pyz),
        "mass": mass,
        "px": pxz,
        "py": pyz,
        "pz": pzz,
        "e": ez,
        "z_ids": {m1[2], m2[2]},
        "muons": (m1, m2),
    }


def filter_charged_tracks(
    final_particles: Iterable[FinalParticle],
    exclude_ids: Optional[Iterable[int]] = None,
    pt_min: float = 0.0,
    eta_max: Optional[float] = None,
) -> List[Tuple[float, float, float, float]]:
    """Filtra partículas carregadas estáveis retornando lista de (px, py, pz, e)."""
    excl = set(exclude_ids) if exclude_ids is not None else set()
    tracks: List[Tuple[float, float, float, float]] = []
    for pid_id, pid, px, py, pz, e in final_particles:
        if pid_id in excl or abs(pid) not in CHARGED_STABLE_PIDS:
            continue
        pt = math.hypot(px, py)
        if pt_min > 0.0 and pt < pt_min:
            continue
        if eta_max is not None and math.isfinite(eta_max):
            if pt <= 0.0 or abs(math.asinh(pz / pt)) >= eta_max:
                continue
        tracks.append((px, py, pz, e))
    return tracks
