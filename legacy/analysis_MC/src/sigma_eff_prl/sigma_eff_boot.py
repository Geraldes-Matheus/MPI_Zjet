"""
sigma_eff_boot.py -- covariancia COMPLETA entre os limiares de sigma_eff(ptj,min) por bootstrap.

Por que: os limiares sao cumulativos (os mesmos jatos entram em varios limiares), entao os
sigma_eff(ptj,min) sao correlacionados. O bootstrap reamostra JOBS/ARQUIVOS inteiros (que sao
independentes) e recalcula TODOS os limiares juntos -> matriz de covariancia correta.

  lado Z   : reamostra os jobs ON e os jobs OFF independentemente
  lado jato: reamostra os arquivos dentro de cada bin de pTHat (sigma_b fixo, vem do sidecar)
"""
import glob, os
import numpy as np


def load_z_partials(zdir, label, cz, grid, sfx="", prefix="partial_sigeff_"):
    """jobs do lado Z a partir dos partials. Retorna (S[n_jobs,n_thr], N[n_jobs]).
    sfx: "" (|y|<ymax) ou "_ally" (sem corte de rapidez). prefix antigo: "partial_onoffmix_"."""
    files = sorted(glob.glob(os.path.join(zdir, f"{prefix}{label}_*.npz")))
    if not files:
        raise FileNotFoundError(f"nenhum {prefix}{label}_*.npz em {zdir}")
    S, N = [], []
    for fp in files:
        d = np.load(fp)
        k = f"njets_above_{cz}{sfx}_sumw"
        if k not in d.files:
            raise KeyError(f"{os.path.basename(fp)} nao tem {k}: rode o worker (v2) em TODOS os jobs {label}")
        g = np.asarray(d["bins_njets_above"], float)
        if len(g) != len(grid) or not np.allclose(g, grid):
            raise ValueError(f"grade de {fp} difere da grade do npz")
        S.append(np.asarray(d[k], float)); N.append(float(np.asarray(d[f"ptz_{cz}_norm"]).ravel()[0]))
    return np.array(S), np.array(N)


def load_z_jobs_npz(data, label, cz, sfx=""):
    """jobs do lado Z a partir do npz do merge v2 (chaves <lab>_jobs_*). None se nao existirem."""
    kS, kN = f"{label}_jobs_njets_above_{cz}{sfx}_sumw", f"{label}_jobs_ptz_{cz}_norm"
    if kS not in data.files or kN not in data.files:
        return None
    return np.asarray(data[kS], float), np.asarray(data[kN], float)


def point_estimate(Son, Non, Soff, Noff, groups):
    n_pure = Son.sum(0) / Non.sum() - Soff.sum(0) / Noff.sum()
    sj = sum(g["sigma_b"] * g["S1"].sum(0) / g["N"].sum() for g in groups)
    return sj, n_pure


def bootstrap_sigma_eff(Son, Non, Soff, Noff, groups, B=2000, seed=1):
    rng = np.random.default_rng(seed)
    n_thr = Son.shape[1]
    out = np.full((B, n_thr), np.nan)
    for b in range(B):
        i = rng.integers(0, len(Non), len(Non)); j = rng.integers(0, len(Noff), len(Noff))
        n_pure = Son[i].sum(0) / Non[i].sum() - Soff[j].sum(0) / Noff[j].sum()
        sj = np.zeros(n_thr)
        for g in groups:
            k = rng.integers(0, len(g["N"]), len(g["N"]))
            sj += g["sigma_b"] * g["S1"][k].sum(0) / g["N"][k].sum()
        good = n_pure > 0
        out[b, good] = sj[good] / n_pure[good]
    return out


def cov_from_boot(xs, sel):
    """covariancia dos limiares 'sel' usando so as réplicas em que todos sao finitos."""
    X = xs[:, sel]
    ok = np.all(np.isfinite(X), axis=1)
    if ok.sum() < 20:
        raise RuntimeError("replicas validas insuficientes")
    return np.cov(X[ok].T, ddof=1).reshape(len(sel), len(sel)), int(ok.sum())


def gls_const(x, C):
    """media (constante) por minimos quadrados generalizados com covariancia completa."""
    Ci = np.linalg.pinv(C)
    one = np.ones(len(x)); den = float(one @ Ci @ one)
    m = float(one @ Ci @ x) / den
    r = x - m
    return m, 1.0 / np.sqrt(den), float(r @ Ci @ r), len(x) - 1


def pure_mpi(Son, Non, Soff, Noff):
    """<n>_pure-MPI = ON/N_ON - OFF/N_OFF (somas sobre os jobs dados)."""
    return Son.sum(0) / Non.sum() - Soff.sum(0) / Noff.sum()


def bootstrap_r152(on, off, B=2000, seed=1):
    """r_15/2 = <n>^{pure-MPI}_{cz15} / <n>^{pure-MPI}_{cz2}  (Eq. 6 do PRL).
    on/off: dict com S2, N2, S15, N15 (arrays por job, mesma ordem de jobs para cz2 e cz15).
    Os MESMOS jobs sao reamostrados para cz2 e cz15 (a amostra cz2 esta contida na cz15 -> correlacionadas);
    ON e OFF sao reamostrados independentemente. Retorna (r_pontual, n2, n15, R[B,n_thr], N2b, N15b)."""
    rng = np.random.default_rng(seed)
    n2 = pure_mpi(on["S2"], on["N2"], off["S2"], off["N2"])
    n15 = pure_mpi(on["S15"], on["N15"], off["S15"], off["N15"])
    with np.errstate(divide="ignore", invalid="ignore"):
        r0 = np.where(n2 > 0, n15 / n2, np.nan)
    nthr = on["S2"].shape[1]
    R = np.full((B, nthr), np.nan); A2 = np.full((B, nthr), np.nan); A15 = np.full((B, nthr), np.nan)
    for b in range(B):
        i = rng.integers(0, len(on["N2"]), len(on["N2"])); j = rng.integers(0, len(off["N2"]), len(off["N2"]))
        a2 = pure_mpi(on["S2"][i], on["N2"][i], off["S2"][j], off["N2"][j])
        a15 = pure_mpi(on["S15"][i], on["N15"][i], off["S15"][j], off["N15"][j])
        A2[b], A15[b] = a2, a15
        good = a2 > 0
        R[b, good] = a15[good] / a2[good]
    return r0, n2, n15, R, A2, A15


def chi2_vs_value(x, C, value=1.0, rcond=1e-10):
    """chi2 de (x - value) com covariancia C (pseudo-inversa; ndf = posto de C)."""
    Ci = np.linalg.pinv(C, rcond=rcond)
    r = np.asarray(x, float) - value
    return float(r @ Ci @ r), int(np.linalg.matrix_rank(C, tol=rcond * np.linalg.norm(C, 2)))
