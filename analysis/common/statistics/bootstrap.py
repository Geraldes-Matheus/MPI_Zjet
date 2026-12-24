"""Bootstrap por job/arquivo e ajuste GLS para sigma_eff (Eq. 5) e r_15/2 (Eq. 6)."""

from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def load_z_partials(
    zdir: str,
    label: str,
    cz: str,
    grid: np.ndarray,
    sfx: str = "",
    prefix: str = "partial_sigeff_",
) -> Tuple[np.ndarray, np.ndarray]:
    """Carrega jobs do lado Z a partir dos arquivos parciais (.npz).

    Retorna `(S[n_jobs, n_thr], N[n_jobs])`.
    """
    files = sorted(glob.glob(os.path.join(zdir, f"{prefix}{label}_*.npz")))
    if not files:
        raise FileNotFoundError(f"nenhum {prefix}{label}_*.npz em {zdir}")
    S: List[np.ndarray] = []
    N: List[float] = []
    for fp in files:
        with np.load(fp) as d:
            k = f"njets_above_{cz}{sfx}_sumw"
            if k not in d.files:
                raise KeyError(
                    f"{os.path.basename(fp)} nao tem {k}: rode o worker (v2) em TODOS os jobs {label}"
                )
            g = np.asarray(d["bins_njets_above"], float)
            if len(g) != len(grid) or not np.allclose(g, grid):
                raise ValueError(f"grade de {fp} difere da grade do npz")
            S.append(np.asarray(d[k], float))
            N.append(float(np.asarray(d[f"ptz_{cz}_norm"]).ravel()[0]))
    return np.array(S), np.array(N)


def load_z_job_ids_npz(data: Any, label: str) -> Optional[np.ndarray]:
    """Carrega os GLOBAL_IDs por job do npz mesclado (`<lab>_jobs_global_id`).

    Retorna None se o campo nao existir ou contiver IDs invalidos (< 0).
    """
    k = f"{label}_jobs_global_id"
    if k not in data.files:
        return None
    ids = np.asarray(data[k], dtype=np.int64).ravel()
    if len(ids) == 0 or np.any(ids < 0):
        return None
    return ids


def align_paired_arrays(
    arrays_on: Sequence[np.ndarray],
    arrays_off: Sequence[np.ndarray],
    id_on: Optional[np.ndarray] = None,
    id_off: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], Optional[np.ndarray]]:
    """Alinha arrays ON e OFF pela chave GLOBAL_ID (ou por indice se IDs ausentes).

    Quando id_on e id_off sao fornecidos, faz intersecao ordenada garantindo que
    cada linha i em ON corresponda exatamente ao mesmo LHE/GLOBAL_ID que a linha i em OFF.
    """
    if id_on is not None and id_off is not None:
        id_on = np.asarray(id_on, dtype=np.int64).ravel()
        id_off = np.asarray(id_off, dtype=np.int64).ravel()
        if len(set(id_on.tolist())) != len(id_on) or len(set(id_off.tolist())) != len(id_off):
            raise ValueError("GLOBAL_ID duplicado em ON ou OFF; nao e' possivel parear com seguranca.")
        idx_on = {int(gid): i for i, gid in enumerate(id_on)}
        idx_off = {int(gid): i for i, gid in enumerate(id_off)}
        common = np.array(sorted(set(idx_on) & set(idx_off)), dtype=np.int64)
        if len(common) == 0:
            raise ValueError("Nenhum GLOBAL_ID em comum entre ON e OFF.")
        sel_on = [idx_on[int(g)] for g in common]
        sel_off = [idx_off[int(g)] for g in common]
        return (
            [np.asarray(a)[sel_on] for a in arrays_on],
            [np.asarray(a)[sel_off] for a in arrays_off],
            common,
        )
    n_on = len(arrays_on[0])
    n_off = len(arrays_off[0])
    if n_on != n_off:
        raise ValueError(
            f"Nao e' possivel parear sem GLOBAL_ID: n_on={n_on} != n_off={n_off}"
        )
    return [np.asarray(a) for a in arrays_on], [np.asarray(a) for a in arrays_off], None


def load_z_jobs_npz(
    data: Any,
    label: str,
    cz: str,
    sfx: str = "",
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Carrega jobs do lado Z do npz mesclado (`<lab>_jobs_*`). None se ausentes."""
    kS = f"{label}_jobs_njets_above_{cz}{sfx}_sumw"
    kN = f"{label}_jobs_ptz_{cz}_norm"
    if kS not in data.files or kN not in data.files:
        return None
    return np.asarray(data[kS], float), np.asarray(data[kN], float)


def point_estimate(
    Son: np.ndarray,
    Non: np.ndarray,
    Soff: np.ndarray,
    Noff: np.ndarray,
    groups: Sequence[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula estimativa pontual (sigma_jet, <n>_pure-MPI) a partir dos jobs."""
    n_pure = Son.sum(0) / Non.sum() - Soff.sum(0) / Noff.sum()
    sj = sum(g["sigma_b"] * g["S1"].sum(0) / g["N"].sum() for g in groups)
    return sj, n_pure


def bootstrap_sigma_eff(
    Son: np.ndarray,
    Non: np.ndarray,
    Soff: np.ndarray,
    Noff: np.ndarray,
    groups: Sequence[Dict[str, Any]],
    B: int = 2000,
    seed: int = 1,
    paired: bool = False,
) -> np.ndarray:
    """Reamostragem bootstrap por job (pareada ON/OFF quando `paired=True`)."""
    if paired and len(Non) != len(Noff):
        raise ValueError(f"bootstrap pareado exige len(Non)==len(Noff), obtido {len(Non)} vs {len(Noff)}")
    rng = np.random.default_rng(seed)
    n_thr = Son.shape[1]
    out = np.full((B, n_thr), np.nan)
    for b in range(B):
        i = rng.integers(0, len(Non), len(Non))
        j = i if paired else rng.integers(0, len(Noff), len(Noff))
        n_pure = Son[i].sum(0) / Non[i].sum() - Soff[j].sum(0) / Noff[j].sum()
        sj = np.zeros(n_thr)
        for g in groups:
            k = rng.integers(0, len(g["N"]), len(g["N"]))
            sj += g["sigma_b"] * g["S1"][k].sum(0) / g["N"][k].sum()
        good = n_pure > 0
        out[b, good] = sj[good] / n_pure[good]
    return out


def cov_from_boot(xs: np.ndarray, sel: Sequence[int]) -> Tuple[np.ndarray, int]:
    """Covariância dos limiares `sel` usando apenas réplicas com todos os valores finitos."""
    X = xs[:, sel]
    ok = np.all(np.isfinite(X), axis=1)
    if ok.sum() < 20:
        raise RuntimeError("replicas validas insuficientes")
    return np.cov(X[ok].T, ddof=1).reshape(len(sel), len(sel)), int(ok.sum())


def gls_const(x: np.ndarray, C: np.ndarray) -> Tuple[float, float, float, int]:
    """Média constante por mínimos quadrados generalizados (GLS) com covariância completa."""
    Ci = np.linalg.pinv(C)
    one = np.ones(len(x))
    den = float(one @ Ci @ one)
    m = float(one @ Ci @ x) / den
    r = x - m
    return m, 1.0 / float(np.sqrt(den)), float(r @ Ci @ r), len(x) - 1


def pure_mpi(Son: np.ndarray, Non: np.ndarray, Soff: np.ndarray, Noff: np.ndarray) -> np.ndarray:
    """<n>_pure-MPI = ON/N_ON - OFF/N_OFF."""
    return Son.sum(0) / Non.sum() - Soff.sum(0) / Noff.sum()


def bootstrap_r152(
    on: Dict[str, np.ndarray],
    off: Dict[str, np.ndarray],
    B: int = 2000,
    seed: int = 1,
    paired: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap correlacionado entre cz2 e cz15 para r_15/2 (Eq. 6 do PRL)."""
    if paired and len(on["N2"]) != len(off["N2"]):
        raise ValueError(
            f"bootstrap pareado exige len(on)==len(off), obtido {len(on['N2'])} vs {len(off['N2'])}"
        )
    rng = np.random.default_rng(seed)
    n2 = pure_mpi(on["S2"], on["N2"], off["S2"], off["N2"])
    n15 = pure_mpi(on["S15"], on["N15"], off["S15"], off["N15"])
    with np.errstate(divide="ignore", invalid="ignore"):
        r0 = np.where(n2 > 0, n15 / n2, np.nan)
    nthr = on["S2"].shape[1]
    R = np.full((B, nthr), np.nan)
    A2 = np.full((B, nthr), np.nan)
    A15 = np.full((B, nthr), np.nan)
    for b in range(B):
        i = rng.integers(0, len(on["N2"]), len(on["N2"]))
        j = i if paired else rng.integers(0, len(off["N2"]), len(off["N2"]))
        a2 = pure_mpi(on["S2"][i], on["N2"][i], off["S2"][j], off["N2"][j])
        a15 = pure_mpi(on["S15"][i], on["N15"][i], off["S15"][j], off["N15"][j])
        A2[b], A15[b] = a2, a15
        good = a2 > 0
        R[b, good] = a15[good] / a2[good]
    return r0, n2, n15, R, A2, A15


def bootstrap_sigeff_and_r152_joint(
    on: Dict[str, np.ndarray],
    off: Dict[str, np.ndarray],
    groups: Sequence[Dict[str, Any]],
    B: int = 2000,
    seed: int = 1,
    paired: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap conjunto de sigma_eff(cz2), sigma_eff(cz15) e r_15/2 na mesma amostra/covariancia."""
    if paired and len(on["N2"]) != len(off["N2"]):
        raise ValueError(
            f"bootstrap pareado exige len(on)==len(off), obtido {len(on['N2'])} vs {len(off['N2'])}"
        )
    rng = np.random.default_rng(seed)
    n2 = pure_mpi(on["S2"], on["N2"], off["S2"], off["N2"])
    n15 = pure_mpi(on["S15"], on["N15"], off["S15"], off["N15"])
    sj0 = sum(g["sigma_b"] * g["S1"].sum(0) / g["N"].sum() for g in groups)
    with np.errstate(divide="ignore", invalid="ignore"):
        seff2_0 = np.where((n2 > 0) & (sj0 > 0), sj0 / n2, np.nan)
        seff15_0 = np.where((n15 > 0) & (sj0 > 0), sj0 / n15, np.nan)
        r0 = np.where(n2 > 0, n15 / n2, np.nan)

    nthr = on["S2"].shape[1]
    b_seff2 = np.full((B, nthr), np.nan)
    b_seff15 = np.full((B, nthr), np.nan)
    b_r = np.full((B, nthr), np.nan)
    b_ratio_seff = np.full((B, nthr), np.nan)

    for b in range(B):
        i = rng.integers(0, len(on["N2"]), len(on["N2"]))
        j = i if paired else rng.integers(0, len(off["N2"]), len(off["N2"]))
        a2 = pure_mpi(on["S2"][i], on["N2"][i], off["S2"][j], off["N2"][j])
        a15 = pure_mpi(on["S15"][i], on["N15"][i], off["S15"][j], off["N15"][j])
        sj = np.zeros(nthr)
        for g in groups:
            k = rng.integers(0, len(g["N"]), len(g["N"]))
            sj += g["sigma_b"] * g["S1"][k].sum(0) / g["N"][k].sum()

        g2 = (a2 > 0) & (sj > 0)
        g15 = (a15 > 0) & (sj > 0)
        gb = g2 & g15
        b_seff2[b, g2] = sj[g2] / a2[g2]
        b_seff15[b, g15] = sj[g15] / a15[g15]
        b_r[b, a2 > 0] = a15[a2 > 0] / a2[a2 > 0]
        b_ratio_seff[b, gb] = b_seff2[b, gb] / b_seff15[b, gb]

    return seff2_0, seff15_0, r0, b_seff2, b_seff15, b_r, b_ratio_seff


def chi2_vs_value(
    x: np.ndarray,
    C: np.ndarray,
    value: float = 1.0,
    rcond: float = 1e-10,
) -> Tuple[float, int]:
    """chi2 de (x - value) com covariância C (pseudo-inversa; ndf = posto de C)."""
    Ci = np.linalg.pinv(C, rcond=rcond)
    r = np.asarray(x, float) - value
    rank = int(np.linalg.matrix_rank(C, tol=rcond * np.linalg.norm(C, 2)))
    return float(r @ Ci @ r), rank
