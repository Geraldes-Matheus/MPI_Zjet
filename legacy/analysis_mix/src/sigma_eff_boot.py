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


def load_z_partials(zdir, label, cz, grid):
    files = sorted(glob.glob(os.path.join(zdir, f"partial_onoffmix_{label}_*.npz")))
    if not files:
        raise FileNotFoundError(f"nenhum partial_onoffmix_{label}_*.npz em {zdir}")
    S, N = [], []
    for fp in files:
        d = np.load(fp)
        k = f"njets_above_{cz}_sumw"
        if k not in d.files:
            raise KeyError(f"{os.path.basename(fp)} nao tem {k}: rode o worker patchado em TODOS os jobs {label}")
        g = np.asarray(d["bins_njets_above"], float)
        if len(g) != len(grid) or not np.allclose(g, grid):
            raise ValueError(f"grade de {fp} difere da grade do npz")
        S.append(np.asarray(d[k], float)); N.append(float(np.asarray(d[f"ptz_{cz}_norm"]).ravel()[0]))
    return np.array(S), np.array(N)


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
