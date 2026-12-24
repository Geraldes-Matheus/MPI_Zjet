#!/usr/bin/env python3
"""
audit_mix_covariance.py

Audita a estabilidade da matriz de covariancia jackknife do MIX (e dos ajustes
`rate+shape` e `shape_fit`) em funcao do numero de jobs independentes N:
  - Autovalores (min, max, nao-positivos) e numero de condicionamento kappa = lmax/lmin
  - Distancia de Frobenius da matriz de correlacao em relacao ao conjunto completo (N_max)
  - Estabilidade de f_DPS, sigma_eff, err_sigma e chi2/ndof em N = 20, 34, 50, 65, ...

Uso:
  python3 -m analysis.dps_template_fit.src.audit_mix_covariance <merged_v2.npz> \
      --cut cz2 --sel eq2 --obs dptrel ds --n-list 20 34 50 65 --outdir DIR
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.dps_template_fit.src.closure_test import StackJobs
from analysis.dps_template_fit.src.fit_fdps import Jobs, mk_rate, mk_shape, run_one


def matrix_diagnostics(C: np.ndarray) -> Dict[str, Any]:
    """Calcula autovalores, numero de condicionamento e matriz de correlacao."""
    C_sym = 0.5 * (C + C.T)
    evals = np.linalg.eigvalsh(C_sym)
    lmin = float(evals[0])
    lmax = float(evals[-1])
    n_nonpos = int(np.sum(evals <= 0.0))
    kappa = float(lmax / lmin) if lmin > 0.0 else float("inf")
    sd = np.sqrt(np.clip(np.diag(C_sym), 0.0, None))
    denom = np.outer(sd, sd)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0, C_sym / denom, 0.0)
    return {
        "dim": int(C.shape[0]),
        "lambda_min": lmin,
        "lambda_max": lmax,
        "n_nonpos": n_nonpos,
        "kappa": kappa,
        "corr": corr,
    }


def _reduced_shape_indices(pm: np.ndarray, n_obs: int) -> np.ndarray:
    """Remove o ultimo bin positivo de cada observavel (vinculo sum p = 1)."""
    nb = len(pm) // n_obs
    keep = []
    for k in range(n_obs):
        ids = [i for i in range(k * nb, (k + 1) * nb) if pm[i] > 0]
        keep += ids[:-1]
    return np.array(keep, dtype=int)


def run_mix_cov_audit(
    npz_path: str,
    outdir: str,
    cut: str = "cz2",
    sel: str = "eq2",
    obs: Sequence[str] = ("dptrel", "ds"),
    sps_label: str = "off",
    n_list: Sequence[int] = (20, 34, 50, 65),
    n_draws: int = 5,
    seed: int = 7,
) -> Dict[str, Any]:
    os.makedirs(outdir, exist_ok=True)
    d = np.load(npz_path)
    J_on = Jobs(d, "on")
    J_sp = Jobs(d, sps_label)
    J_mx = Jobs(d, "mix")
    J_max = J_mx.J

    ns = sorted({n for n in n_list if 3 <= n <= J_max} | {J_max})
    rng = np.random.default_rng(seed)

    ft_fn, _ = mk_rate([obs[0]], sel, cut, norm="nz0")
    fs_fn, _ = mk_shape(list(obs), sel, cut)

    # Referencia completa (N = J_max)
    _, CT_ref = J_mx.jk(ft_fn)
    pm_ref, Cpm_ref_full = J_mx.jk(fs_fn)
    keep_red = _reduced_shape_indices(pm_ref, len(obs))
    diag_T_ref = matrix_diagnostics(CT_ref)
    diag_S_ref = matrix_diagnostics(Cpm_ref_full[np.ix_(keep_red, keep_red)])

    rows: List[Dict[str, Any]] = []
    for N in ns:
        draws = 1 if N == J_max else max(1, int(n_draws))
        sub_stats = []
        for _ in range(draws):
            idx = np.arange(J_max) if N == J_max else rng.choice(J_max, size=N, replace=False)
            mx_sub = StackJobs({k: v[idx] for k, v in J_mx.stk.items()})
            _, CT = mx_sub.jk(ft_fn)
            _, Cpm_full = mx_sub.jk(fs_fn)
            dT = matrix_diagnostics(CT)
            dS = matrix_diagnostics(Cpm_full[np.ix_(keep_red, keep_red)])
            frob_T = float(np.linalg.norm(dT["corr"] - diag_T_ref["corr"], ord="fro"))
            frob_S = float(np.linalg.norm(dS["corr"] - diag_S_ref["corr"], ord="fro"))

            res = run_one(d, {"on": J_on, sps_label: J_sp, "mix": mx_sub}, cut, sel, list(obs), sps_label, outdir, plot=False)
            rf, sf = res["rate_fit"], res["shape_fit"]
            sub_stats.append({
                "kappa_T": dT["kappa"],
                "lmin_T": dT["lambda_min"],
                "n_nonpos_T": dT["n_nonpos"],
                "frob_corr_T": frob_T,
                "kappa_S": dS["kappa"],
                "lmin_S": dS["lambda_min"],
                "n_nonpos_S": dS["n_nonpos"],
                "frob_corr_S": frob_S,
                "rate_f": float(rf["f_dps"]),
                "rate_seff": float(rf["sigma_eff"]),
                "rate_p": float(rf["p"]),
                "shape_f": float(sf["f"]),
                "shape_seff": float(sf["sigma_eff_approx"]),
                "shape_p": float(sf["p"]),
            })

        def _agg(key: str) -> Dict[str, float]:
            vals = np.array([s[key] for s in sub_stats], float)
            fin = vals[np.isfinite(vals)]
            if len(fin) == 0:
                return {"mean": float("nan"), "std": float("nan")}
            return {"mean": float(np.mean(fin)), "std": float(np.std(fin, ddof=1) if len(fin) > 1 else 0.0)}

        row = {
            "N_mix": int(N),
            "n_draws": draws,
            "jackknife_active_rate": bool(N >= 3 * diag_T_ref["dim"]),
            "jackknife_active_shape": bool(N >= 3 * len(obs) * (len(pm_ref) // len(obs))),
            "kappa_T": _agg("kappa_T"),
            "frob_corr_T": _agg("frob_corr_T"),
            "n_nonpos_T_max": int(max(s["n_nonpos_T"] for s in sub_stats)),
            "kappa_S": _agg("kappa_S"),
            "frob_corr_S": _agg("frob_corr_S"),
            "n_nonpos_S_max": int(max(s["n_nonpos_S"] for s in sub_stats)),
            "rate_f": _agg("rate_f"),
            "rate_seff": _agg("rate_seff"),
            "rate_p": _agg("rate_p"),
            "shape_f": _agg("shape_f"),
            "shape_seff": _agg("shape_seff"),
            "shape_p": _agg("shape_p"),
        }
        rows.append(row)

    out = {"npz": npz_path, "cut": cut, "sel": sel, "obs": list(obs), "J_max": J_max, "rows": rows}
    with open(os.path.join(outdir, f"mix_cov_audit_{cut}_{sel}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    lines = [
        f"=== Auditoria de Estabilidade da Covariancia MIX ({cut}, {sel}, J_max={J_max}) ===",
        f"{'N':>4s} {'jkT':>4s} {'jkS':>4s} | {'kappa_T':>9s} {'frobT':>7s} {'seff_rate':>10s} {'f_rate':>8s} | {'kappa_S':>9s} {'frobS':>7s} {'f_shape':>8s}",
    ]
    for r in rows:
        lines.append(
            f"{r['N_mix']:4d} {'Y' if r['jackknife_active_rate'] else 'N':>4s} {'Y' if r['jackknife_active_shape'] else 'N':>4s} | "
            f"{r['kappa_T']['mean']:9.2e} {r['frob_corr_T']['mean']:7.3f} {r['rate_seff']['mean']:10.3f} {r['rate_f']['mean']:8.4f} | "
            f"{r['kappa_S']['mean']:9.2e} {r['frob_corr_S']['mean']:7.3f} {r['shape_f']['mean']:8.4f}"
        )
    with open(os.path.join(outdir, f"mix_cov_audit_{cut}_{sel}.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Plot de estabilidade
    xs = np.array([r["N_mix"] for r in rows])
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    ax1.plot(xs, [r["kappa_T"]["mean"] for r in rows], "o-", label=f"rate [{obs[0]}]")
    ax1.plot(xs, [r["kappa_S"]["mean"] for r in rows], "s-", label=f"shape [{'+'.join(obs)}]")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$N_{\mathrm{jobs}}$ (MIX)")
    ax1.set_ylabel(r"Condicionamento $\kappa = \lambda_{\max}/\lambda_{\min}$")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.3)

    ax2.errorbar(xs, [r["rate_seff"]["mean"] for r in rows], yerr=[r["rate_seff"]["std"] for r in rows], fmt="o-", label="rate+shape")
    ax2.errorbar(xs, [r["shape_seff"]["mean"] for r in rows], yerr=[r["shape_seff"]["std"] for r in rows], fmt="s-", label="shape")
    ax2.set_xlabel(r"$N_{\mathrm{jobs}}$ (MIX)")
    ax2.set_ylabel(r"$\sigma_{\mathrm{eff}}$ [mb]")
    ax2.legend(frameon=False)
    ax2.grid(alpha=0.3)

    ax3.errorbar(xs, [r["rate_f"]["mean"] for r in rows], yerr=[r["rate_f"]["std"] for r in rows], fmt="o-", label="rate+shape")
    ax3.errorbar(xs, [r["shape_f"]["mean"] for r in rows], yerr=[r["shape_f"]["std"] for r in rows], fmt="s-", label="shape")
    ax3.set_xlabel(r"$N_{\mathrm{jobs}}$ (MIX)")
    ax3.set_ylabel(r"$f_{\mathrm{DPS}}$")
    ax3.legend(frameon=False)
    ax3.grid(alpha=0.3)

    fig.suptitle(f"Estabilidade da Covariancia MIX ({cut}, {sel})", fontsize=11)
    fig.savefig(os.path.join(outdir, f"mix_cov_stability_{cut}_{sel}.png"), dpi=150)
    plt.close(fig)

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Auditoria de estabilidade da covariancia MIX em funcao de N_jobs")
    ap.add_argument("npz")
    ap.add_argument("--cut", default="cz2", choices=["incl", "cz20", "cz10", "cz5", "cz2"])
    ap.add_argument("--sel", default="eq2", choices=["ge2", "eq2"])
    ap.add_argument("--obs", nargs="+", default=["dptrel", "ds"], choices=["dptrel", "ds", "dphijj"])
    ap.add_argument("--sps", default="off", choices=["off", "sps", "sps01"])
    ap.add_argument("--n-list", type=int, nargs="+", default=[20, 34, 50, 65])
    ap.add_argument("--n-draws", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    run_mix_cov_audit(
        args.npz,
        args.outdir,
        cut=args.cut,
        sel=args.sel,
        obs=args.obs,
        sps_label=args.sps,
        n_list=args.n_list,
        n_draws=args.n_draws,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
