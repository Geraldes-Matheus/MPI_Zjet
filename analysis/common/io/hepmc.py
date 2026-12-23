"""Utilitários de I/O e nomenclatura para arquivos HepMC."""

from __future__ import annotations

import math
import os
from typing import Any, Iterator, Tuple

DEFAULT_MAX_ABS_WEIGHT = 1e7


def get_max_abs_weight(default: float = DEFAULT_MAX_ABS_WEIGHT) -> float:
    """Lê MAX_ABS_WEIGHT do ambiente (<=0 desativa o corte retornando math.inf)."""
    raw = os.environ.get("MAX_ABS_WEIGHT", "").strip()
    if not raw:
        return float(default)
    val = float(raw)
    return math.inf if val <= 0 else val


def read_event_weight(event: Any, max_abs_weight: float | None = None) -> Tuple[float, bool]:
    """Lê o peso nominal do evento e valida contra NaN/inf e spikes extremos (DECISION-007).

    Retorna `(peso, ok)`. Quando `ok` é False, o chamador deve pular o evento.
    """
    limit = get_max_abs_weight() if max_abs_weight is None else float(max_abs_weight)
    weights = getattr(event, "weights", None)
    w = float(weights[0]) if weights else 1.0
    if not math.isfinite(w):
        return w, False
    if math.isfinite(limit) and abs(w) > limit:
        return w, False
    return w, True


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
