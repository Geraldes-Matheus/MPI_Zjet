"""Carregador de configuração independente de shell para o projeto MPI_Zjet.

Funciona localmente (Windows/Linux), no lxplus e dentro de workers HTCondor sem
exigir `source` prévio de scripts bash.

Ordem de precedência (maior para menor):
  1. Variáveis de ambiente já definidas no processo (`os.environ`).
  2. Arquivo apontado por `env_file` (argumento) ou pela env var `MPI_ZJET_ENV`.
  3. `<repo_root>/config/cern.env` (se existir).
  4. `<repo_root>/config/paths.example.env` (fallback padrão).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Optional

_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def repo_root() -> Path:
    """Retorna a raiz do repositório (`MPI_Zjet/`)."""
    return Path(__file__).resolve().parent.parent


def _resolve_env_file(env_file: Optional[os.PathLike | str] = None) -> Optional[Path]:
    if env_file is not None:
        return Path(env_file)
    from_env = os.environ.get("MPI_ZJET_ENV")
    if from_env:
        return Path(from_env)
    cfg_dir = repo_root() / "config"
    cern_env = cfg_dir / "cern.env"
    if cern_env.is_file():
        return cern_env
    example_env = cfg_dir / "paths.example.env"
    if example_env.is_file():
        return example_env
    return None


def _parse_env_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            values[key] = val
    return values


def _expand_vars(raw: Dict[str, str]) -> Dict[str, str]:
    merged: Dict[str, str] = dict(raw)
    # Permite que variáveis de ambiente do sistema participem da expansão.
    for k, v in os.environ.items():
        merged[k] = v

    def _sub(text: str, lookup: Dict[str, str]) -> str:
        return _VAR_PATTERN.sub(
            lambda m: lookup.get(m.group(1) or m.group(2), m.group(0)), text
        )

    resolved: Dict[str, str] = {}
    for key in raw:
        val = os.environ.get(key, raw[key])
        for _ in range(5):
            new_val = _sub(val, {**merged, **resolved})
            if new_val == val:
                break
            val = new_val
        resolved[key] = val
    return resolved


def load_config(env_file: Optional[os.PathLike | str] = None) -> Dict[str, str]:
    """Carrega variáveis de configuração aplicando precedência do ambiente do sistema."""
    target = _resolve_env_file(env_file)
    if target is None or not target.is_file():
        return {}
    raw = _parse_env_file(target)
    return _expand_vars(raw)


def get_path(
    key: str,
    default: Optional[str] = None,
    required: bool = False,
    env_file: Optional[os.PathLike | str] = None,
) -> Optional[str]:
    """Obtém uma chave de caminho da configuração/ambiente."""
    if key in os.environ and os.environ[key]:
        return os.environ[key]
    cfg = load_config(env_file=env_file)
    val = cfg.get(key, default)
    if required and not val:
        raise KeyError(f"Variável de configuração obrigatória ausente: {key}")
    return val
