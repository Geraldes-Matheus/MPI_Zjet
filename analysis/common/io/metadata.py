"""Leitura e validação estrita de metadados e grades em arquivos .npz."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np


def extract_meta(npz_data: Any, prefix: str = "meta_") -> Dict[str, float]:
    """Extrai chaves `meta_*` de um objeto .npz como dicionário {nome: float}."""
    return {
        k[len(prefix) :]: float(np.asarray(npz_data[k]).ravel()[0])
        for k in npz_data.files
        if k.startswith(prefix)
    }


def resolve_and_validate_grid(
    npz_data: Any,
    cli_grid: Optional[Sequence[float]] = None,
    grid_key: str = "bins_njets_above",
) -> np.ndarray:
    """Resolve a grade de limiares a partir dos metadados do .npz.

    Exige que `grid_key` exista no `.npz` (sem fallback silencioso). Se `cli_grid`
    for fornecido, valida que tem o mesmo tamanho e valores equivalentes.
    """
    if grid_key not in npz_data.files:
        raise KeyError(
            f"Metadado obrigatório '{grid_key}' ausente no arquivo .npz; "
            "não é seguro assumir uma grade padrão silenciosamente."
        )
    grid_meta = np.asarray(npz_data[grid_key], dtype=float)
    if cli_grid is not None:
        cli_arr = np.asarray(cli_grid, dtype=float)
        if len(cli_arr) != len(grid_meta) or not np.allclose(cli_arr, grid_meta):
            raise ValueError(
                f"--pt-min-grid {cli_arr.tolist()} difere da grade dos metadados {grid_meta.tolist()}"
            )
    return grid_meta


def validate_metadata_match(
    meta_ref: Dict[str, float],
    meta_other: Dict[str, float],
    keys: Iterable[str],
    ignore: bool = False,
    context: str = "metadados",
) -> Dict[str, tuple]:
    """Compara metadados esperados entre dois conjuntos; aborta se houver divergência."""
    diffs = {}
    for k in keys:
        if k in meta_ref and k in meta_other and not np.isclose(meta_ref[k], meta_other[k]):
            diffs[k] = (meta_ref[k], meta_other[k])
    if diffs:
        msg = f"{context}: " + ", ".join(f"{k}: {a:g} vs {b:g}" for k, (a, b) in diffs.items())
        if ignore:
            print(f"[AVISO] cortes diferentes -- {msg}")
        else:
            raise ValueError(f"Cortes incompatíveis ({msg})")
    return diffs
