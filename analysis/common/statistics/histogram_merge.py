"""Utilitários compartilhados para coleta e soma segura de arquivos parciais .npz."""

from __future__ import annotations

import glob
import os
from typing import Dict, Iterable, List

import numpy as np


def collect_npz_files(directory: str, pattern: str) -> List[str]:
    """Lista e ordena arquivos .npz correspondentes a `pattern` em `directory`."""
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo '{pattern}' encontrado em {directory}")
    return files


def sum_npz_keys(files: Iterable[str], keys: Iterable[str]) -> Dict[str, np.ndarray]:
    """Soma as chaves solicitadas ao longo de uma lista de arquivos .npz."""
    key_list = list(keys)
    acc: Dict[str, np.ndarray] = {}
    for fp in files:
        with np.load(fp) as d:
            for k in key_list:
                arr = np.asarray(d[k], dtype=float)
                acc[k] = arr.copy() if k not in acc else acc[k] + arr
    return acc
