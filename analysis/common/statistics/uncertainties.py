"""Propagação geral de incertezas por matriz de covariância e tamanho efetivo de amostra."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def effective_sample_size(sumw: float, sumw2: float) -> float:
    """Retorna N_eff = (sum w)^2 / sum w^2 (0.0 se sumw2 <= 0)."""
    if sumw2 <= 0.0:
        return 0.0
    return float((sumw * sumw) / sumw2)


def propagate_covariance(grad: np.ndarray, cov: np.ndarray) -> float:
    """Calcula Var(g) = grad^T C grad com validação de dimensões."""
    g = np.asarray(grad, dtype=float)
    C = np.asarray(cov, dtype=float)
    if g.ndim != 1 or C.shape != (len(g), len(g)):
        raise ValueError(f"Dimensões incompatíveis: grad={g.shape}, cov={C.shape}")
    var = float(g @ C @ g)
    if var < -1e-12:
        raise ValueError(f"Variância negativa inválida na propagação de covariância: {var}")
    return max(var, 0.0)


def pocket_sigma_eff(
    sigma_b: float,
    f_dps: float,
    r_val: float,
    cov: Optional[np.ndarray] = None,
    errors: Optional[Sequence[float]] = None,
) -> Tuple[float, Optional[float]]:
    """Calcula sigma_eff = (R / f_DPS) * sigma_B e sua incerteza via grad^T C grad.

    Vetor de parâmetros: x = [sigma_B, f_DPS, R].
    Se `cov` for None e `errors=(err_sb, err_f, err_r)` for dado, assume matriz diagonal
    (aproximação independente, aplicável apenas quando correlações forem desprezíveis).
    """
    if f_dps <= 0.0:
        raise ValueError(f"f_dps deve ser positivo, recebido: {f_dps}")
    if sigma_b <= 0.0 or r_val <= 0.0:
        raise ValueError(f"sigma_b e r_val devem ser positivos: sigma_b={sigma_b}, r={r_val}")

    val = float((r_val / f_dps) * sigma_b)
    if cov is None and errors is None:
        return val, None

    if cov is None:
        errs = np.asarray(errors, dtype=float)
        if errs.shape != (3,):
            raise ValueError(f"errors deve ter 3 elementos (sigma_B, f_DPS, R), recebido {errs.shape}")
        C = np.diag(errs ** 2)
    else:
        C = np.asarray(cov, dtype=float)

    grad = np.array(
        [
            r_val / f_dps,
            -(r_val * sigma_b) / (f_dps * f_dps),
            sigma_b / f_dps,
        ],
        dtype=float,
    )
    var = propagate_covariance(grad, C)
    return val, float(np.sqrt(var))
