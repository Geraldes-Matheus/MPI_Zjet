"""Utilitários de I/O e nomenclatura para arquivos HepMC."""

from __future__ import annotations

import os
from typing import Any, Iterator, Tuple


def partial_stem(filepath: str) -> str:
    """Remove extensões .hepmc.gz ou .hepmc do basename do arquivo."""
    base = os.path.basename(filepath)
    for suffix in (".hepmc.gz", ".hepmc"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def partial_sjet_name(filepath: str) -> str:
    """Nome padrão do parcial de sigma_jet correspondente ao arquivo HepMC."""
    return f"partial_sjet_{partial_stem(filepath)}.npz"


def iter_final_state_particles(event: Any) -> Iterator[Tuple[int, int, float, float, float, float]]:
    """Itera sobre partículas de estado final (`status == 1`) retornando (id, pid, px, py, pz, e)."""
    for p in event.particles:
        if p.status == 1:
            m = p.momentum
            yield p.id, p.pid, float(m.px), float(m.py), float(m.pz), float(m.e)
