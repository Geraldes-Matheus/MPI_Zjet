#!/usr/bin/env python3
"""
closure_test.py

Teste de fechamento (closure) estatistico e fisico em pseudo-dados estritamente
disjuntos dos templates:
  - Divide os jobs de `sps` e `mix` (e `sdps` se fornecido) em duas metades
    disjuntas: Metade A (Templates) e Metade B (Pseudo-dados).
  - Para cada f_true in --f-true, injeta sinal DPS sobre a Metade B e roda
    `fit_fdps.run_one` usando os templates da Metade A.
  - Quando --f-sdps > 0 e existir o grupo `sdps` no npz, injeta tambem a
    componente semi-DPS (closure fisico: 3 componentes ajustadas por 2 templates).

Uso:
  python3 -m analysis.dps_template_fit.src.closure_test <merged_v2.npz> \
      --cut cz2 --sel eq2 --obs dptrel ds --f-true 0.1 0.3 0.5 0.7 --outdir DIR
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.dps_template_fit.src.fit_fdps import Jobs, nsel, run_one


class StackJobs:
    """Objeto leve compativel com `fit_fdps.Jobs` construido em memoria."""

    def __init__(self, stk: Dict[str, np.ndarray]):
        self.stk = {k: np.asarray(v, float) for k, v in stk.items()}
        self.J = next(iter(self.stk.values())).shape[0]
        self.tot = {k: v.sum(0) for k, v in self.stk.items()}

    def jk(self, fn):
        full = np.atleast_1d(np.asarray(fn(self.tot), float))
        if self.J < 3:
            return full, None
        vals = np.array(
            [np.atleast_1d(fn({k: self.tot[k] - v[j] for k, v in self.stk.items()})) for j in range(self.J)]
        )
        dev = vals - vals.mean(0)
        return full, (self.J - 1) / self.J * dev.T @ dev


def split_jobs_disjoint(jobs: Jobs, rng: np.random.Generator) -> Tuple[StackJobs, StackJobs]:
    """Divide os jobs em duas metades disjuntas A (templates) e B (pseudo-dados)."""
    if jobs.J < 4:
        raise ValueError(f"Precisa de >=4 jobs para split disjunto, obtido J={jobs.J}")
    perm = rng.permutation(jobs.J)
    mid = jobs.J // 2
    idx_a, idx_b = perm[:mid], perm[mid:]
    return (
        StackJobs({k: v[idx_a] for k, v in jobs.stk.items()}),
        StackJobs({k: v[idx_b] for k, v in jobs.stk.items()}),
    )


def build_pseudo_on(
    sps_b: StackJobs,
    mix_b: StackJobs,
    cut: str,
    sel: str,
    f_true: float,
    sdps_b: Optional[StackJobs] = None,
    f_sdps: float = 0.0,
) -> Tuple[StackJobs, float, float]:
    """Constroi pseudo-dados ON a partir da Metade B com fracao DPS exata `f_true`.

    Retorna `(pseudo_on_jobs, sigma_eff_true, f0_b)`.
    """
    if not (0.0 < f_true < 1.0):
        raise ValueError(f"f_true deve estar em (0, 1), obtido {f_true}")
    if f_sdps < 0.0 or f_true + f_sdps >= 1.0:
        raise ValueError(f"f_true + f_sdps deve estar em (0, 1), obtido {f_true + f_sdps}")

    nz_sps_tot = float(sps_b.tot[f"nz_{cut}"][0])
    f0_b = float(sps_b.tot[f"nj_{cut}"][0][0] / nz_sps_tot)
    r_sps_b = float(nsel(sps_b.tot, cut, sel) / nz_sps_tot)
    T_b = float(nsel(mix_b.tot, cut, sel) / mix_b.tot[f"nz0_{cut}"][0])

    if r_sps_b <= 0 or T_b <= 0 or f0_b <= 0:
        raise RuntimeError(f"Taxas invalidas na Metade B: r_sps={r_sps_b}, T={T_b}, f0={f0_b}")

    if f_sdps > 0.0 and sdps_b is not None:
        r_sdps_b = float(nsel(sdps_b.tot, cut, sel) / sdps_b.tot[f"nz_{cut}"][0])
        # r_on = r_sps + alpha_sdps * r_sdps + g * f0 * T, com fracoes f_sdps e f_true de r_on
        r_on_target = r_sps_b / (1.0 - f_true - f_sdps)
        alpha_sdps = (f_sdps * r_on_target) / r_sdps_b
        g_true = (f_true * r_on_target) / (f0_b * T_b)
    else:
        alpha_sdps = 0.0
        g_true = (f_true / (1.0 - f_true)) * (r_sps_b / (f0_b * T_b))

    sigma_eff_true = 1.0 / g_true

    # Re-escala os somatorios de mix_b por job para a taxa por Z de sps_b
    n_jobs = sps_b.J
    stk: Dict[str, np.ndarray] = {}
    nz_per_sps = sps_b.stk[f"nz_{cut}"][:, 0]
    nz0_mix_tot = float(mix_b.tot[f"nz0_{cut}"][0])
    # Escala linear: cada job j de pseudo_on recebe sps_b[j] + mix_j ponderado por nz_sps[j]
    # mantendo a estrutura de variancia por job (sumw2 escala pelo quadrado do fator).
    # IMPORTANTE: para `nj_*`, somamos APENAS nos bins de multiplicidade >= 2 (`[:, :, 2:]`),
    # nunca em `nj[:, :, 0]` (0 jatos) nem `1`, para nao inflar f0 acima de 1.0!
    scale_mix_total = g_true * f0_b * (nz_sps_tot / nz0_mix_tot)
    weights_j = np.asarray([float(mix_b.stk[k][j % mix_b.J].sum()) if k.startswith("h_") else 1.0 for j in range(n_jobs)])

    for k, arr in sps_b.stk.items():
        if k.startswith("h_") or k.startswith("nj_"):
            out = arr.copy()
            # Distribui variabilidade real job-a-job do MIX ponderada por nz_per_sps
            mix_j = np.array([mix_b.stk[k][j % mix_b.J] for j in range(n_jobs)], dtype=float)
            frac_j = nz_per_sps / nz_sps_tot
            raw_w = mix_j[:, 0] * frac_j.reshape((n_jobs,) + (1,) * (arr.ndim - 1))
            raw_sum = raw_w.sum(0)
            target_sum = scale_mix_total * mix_b.tot[k][0]
            with np.errstate(divide="ignore", invalid="ignore"):
                norm_corr = np.where(raw_sum > 0, target_sum / raw_sum, 0.0)
            add_sumw = raw_w * norm_corr
            add_sumw2 = (mix_j[:, 1] * (frac_j.reshape((n_jobs,) + (1,) * (arr.ndim - 1)) * norm_corr) ** 2)

            if k.startswith("nj_"):
                # So' adiciona nos bins >= 2 jatos (nunca altera nj[0] -> f0 = f0_b!)
                out[:, 0, 2:] += add_sumw[:, 2:]
                out[:, 1, 2:] += add_sumw2[:, 2:]
            else:
                out[:, 0] += add_sumw
                out[:, 1] += add_sumw2

            if alpha_sdps > 0.0 and sdps_b is not None:
                nz_sdps_tot = float(sdps_b.tot[f"nz_{cut}"][0])
                scale_sdps = alpha_sdps * (nz_sps_tot / nz_sdps_tot)
                sdps_j = np.array([sdps_b.stk[k][j % sdps_b.J] for j in range(n_jobs)], dtype=float)
                raw_ws = sdps_j[:, 0] * frac_j.reshape((n_jobs,) + (1,) * (arr.ndim - 1))
                raw_sums = raw_ws.sum(0)
                target_sums = scale_sdps * sdps_b.tot[k][0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    norm_corrs = np.where(raw_sums > 0, target_sums / raw_sums, 0.0)
                add_sw_s = raw_ws * norm_corrs
                add_sw2_s = sdps_j[:, 1] * (frac_j.reshape((n_jobs,) + (1,) * (arr.ndim - 1)) * norm_corrs) ** 2
                if k.startswith("nj_"):
                    out[:, 0, 2:] += add_sw_s[:, 2:]
                    out[:, 1, 2:] += add_sw2_s[:, 2:]
                else:
                    out[:, 0] += add_sw_s
                    out[:, 1] += add_sw2_s
            stk[k] = out
        else:
            stk[k] = arr.copy()

    return StackJobs(stk), sigma_eff_true, f0_b


def run_closure(
    npz_path: str,
    outdir: str,
    cut: str = "cz2",
    sel: str = "eq2",
    obs: Sequence[str] = ("dptrel", "ds"),
    sps_label: str = "off",
    f_true_list: Sequence[float] = (0.1, 0.3, 0.5, 0.7),
    f_sdps: float = 0.0,
    split_seed: int = 42,
) -> Dict[str, Any]:
    os.makedirs(outdir, exist_ok=True)
    d = np.load(npz_path)
    rng = np.random.default_rng(split_seed)

    sps_full = Jobs(d, sps_label)
    mix_full = Jobs(d, "mix")
    sps_a, sps_b = split_jobs_disjoint(sps_full, rng)
    mix_a, mix_b = split_jobs_disjoint(mix_full, rng)

    sdps_a = sdps_b = None
    if f_sdps > 0.0:
        if not any(k.startswith("sdps__") for k in d.files):
            raise KeyError("--f-sdps > 0 requer grupo 'sdps__' no arquivo npz")
        sdps_a, sdps_b = split_jobs_disjoint(Jobs(d, "sdps"), rng)

    # Diagnostico basal do split A vs B no SPS
    va, ca = sps_a.jk(lambda t: np.array([nsel(t, cut, sel) / t[f"nz_{cut}"][0]]))
    vb, cb = sps_b.jk(lambda t: np.array([nsel(t, cut, sel) / t[f"nz_{cut}"][0]]))
    var_ab = float((ca[0, 0] if ca is not None else 0.0) + (cb[0, 0] if cb is not None else 0.0))
    delta_sps = float(vb[0] - va[0])
    z_split = (delta_sps / np.sqrt(var_ab)) if var_ab > 0 else 0.0
    print(f"Split SPS A/B ({cut}, {sel}): r_sps_A={va[0]:.5e}, r_sps_B={vb[0]:.5e}, z_split={z_split:+.2f}")

    records: List[Dict[str, Any]] = []
    for ft in f_true_list:
        pseudo_on, seff_true, f0_b = build_pseudo_on(
            sps_b, mix_b, cut, sel, float(ft), sdps_b=sdps_b, f_sdps=f_sdps
        )
        J_dict = {"on": pseudo_on, sps_label: sps_a, "mix": mix_a}
        res = run_one(d, J_dict, cut, sel, list(obs), sps_label, outdir, plot=False)

        rf = res["rate_fit"]
        sf = res["shape_fit"]
        ef_rf = None
        if rf.get("g", 0.0) > 0 and (rf.get("el") or rf.get("eh")):
            # Propaga erro de g para f_DPS linearmente via f_DPS ~ g * U / r_on
            eg = np.mean([x for x in (rf.get("el"), rf.get("eh")) if x is not None])
            ef_rf = float(rf["f_dps"] * (eg / rf["g"]))
        ef_sf = (
            float(np.mean([x for x in (sf.get("el"), sf.get("eh")) if x is not None]))
            if (sf.get("el") or sf.get("eh"))
            else None
        )

        rec = {
            "f_true": float(ft),
            "f_sdps_injected": float(f_sdps),
            "sigma_eff_true_mb": float(seff_true),
            "f0_B": float(f0_b),
            "integral": res.get("integral", {}),
            "rate_fit": {
                "f_fit": float(rf["f_dps"]),
                "f_err": ef_rf,
                "pull_f": (float(rf["f_dps"] - ft) / ef_rf) if ef_rf else None,
                "sigma_eff_fit": float(rf["sigma_eff"]),
                "rel_bias_sigma": float(rf["sigma_eff"] / seff_true - 1.0) if np.isfinite(rf["sigma_eff"]) else None,
                "chi2": float(rf["chi2"]),
                "ndof": int(rf["ndof"]),
                "p": float(rf["p"]),
            },
            "shape_fit": {
                "f_fit": float(sf["f"]),
                "f_err": ef_sf,
                "pull_f": (float(sf["f"] - ft) / ef_sf) if ef_sf else None,
                "sigma_eff_approx": float(sf["sigma_eff_approx"]),
                "chi2": float(sf["chi2"]),
                "ndof": int(sf["ndof"]),
                "p": float(sf["p"]),
            },
        }
        records.append(rec)

    summary = {
        "npz": npz_path,
        "cut": cut,
        "sel": sel,
        "obs": list(obs),
        "sps": sps_label,
        "split": {
            "sps_A": sps_a.J, "sps_B": sps_b.J, "mix_A": mix_a.J, "mix_B": mix_b.J,
            "r_sps_A": float(va[0]), "r_sps_B": float(vb[0]), "z_split": float(z_split),
        },
        "f_sdps": float(f_sdps),
        "records": records,
    }
    with open(os.path.join(outdir, f"closure_results_{cut}_{sel}.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    txt_lines = [
        f"=== Closure Test ({cut}, {sel}, sps={sps_label}, f_sdps={f_sdps:.2f}) ===",
        f"Split disjunto: SPS A/B={sps_a.J}/{sps_b.J}, MIX A/B={mix_a.J}/{mix_b.J}",
        f"{'f_true':>7s} {'seff_true':>10s} | {'f_rate':>8s} {'pull':>7s} {'seff_rate':>10s} {'p':>7s} | {'f_shape':>8s} {'pull':>7s} {'p':>7s}",
    ]
    for r in records:
        rf, sf = r["rate_fit"], r["shape_fit"]
        pr = f"{rf['pull_f']:7.2f}" if rf["pull_f"] is not None else "    n/a"
        ps_ = f"{sf['pull_f']:7.2f}" if sf["pull_f"] is not None else "    n/a"
        txt_lines.append(
            f"{r['f_true']:7.3f} {r['sigma_eff_true_mb']:10.3f} | "
            f"{rf['f_fit']:8.4f} {pr} {rf['sigma_eff_fit']:10.3f} {rf['p']:7.3f} | "
            f"{sf['f_fit']:8.4f} {ps_} {sf['p']:7.3f}"
        )
    with open(os.path.join(outdir, f"closure_summary_{cut}_{sel}.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(txt_lines) + "\n")
    print("\n".join(txt_lines))

    # Plot linearidade + pulls
    ft_arr = np.array([r["f_true"] for r in records])
    fr_arr = np.array([r["rate_fit"]["f_fit"] for r in records])
    er_arr = np.array([r["rate_fit"]["f_err"] or 0.0 for r in records])
    fs_arr = np.array([r["shape_fit"]["f_fit"] for r in records])
    es_arr = np.array([r["shape_fit"]["f_err"] or 0.0 for r in records])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 6.0), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True, constrained_layout=True)
    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, label="Identidade ($f_{\\mathrm{fit}}=f_{\\mathrm{true}}$)")
    ax1.errorbar(ft_arr, fr_arr, yerr=er_arr, fmt="o", label=f"rate+shape [{obs[0]}]")
    ax1.errorbar(ft_arr + 0.008, fs_arr, yerr=es_arr, fmt="s", label=f"shape [{'+'.join(obs)}]")
    ax1.set_ylabel(r"$f_{\mathrm{DPS}}^{\mathrm{fit}}$")
    ax1.set_title(f"Closure Test (disjunto) — {cut}, {sel}, sps={sps_label}")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.3)

    pr_arr = np.array([r["rate_fit"]["pull_f"] or 0.0 for r in records])
    ps_arr = np.array([r["shape_fit"]["pull_f"] or 0.0 for r in records])
    ax2.axhline(0, color="k", lw=1)
    ax2.axhspan(-2, 2, color="0.9", zorder=0)
    ax2.plot(ft_arr, pr_arr, "o", label="rate+shape")
    ax2.plot(ft_arr + 0.008, ps_arr, "s", label="shape")
    ax2.set_xlabel(r"$f_{\mathrm{DPS}}^{\mathrm{true}}$")
    ax2.set_ylabel("Pull")
    ax2.set_ylim(-4, 4)
    ax2.grid(alpha=0.3)
    fig.savefig(os.path.join(outdir, f"closure_linearity_{cut}_{sel}.png"), dpi=150)
    plt.close(fig)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Closure test em pseudo-dados disjuntos para fit_fdps")
    ap.add_argument("npz")
    ap.add_argument("--cut", default="cz2", choices=["incl", "cz20", "cz10", "cz5", "cz2"])
    ap.add_argument("--sel", default="eq2", choices=["ge2", "eq2"])
    ap.add_argument("--obs", nargs="+", default=["dptrel", "ds"], choices=["dptrel", "ds", "dphijj"])
    ap.add_argument("--sps", default="off", choices=["off", "sps"])
    ap.add_argument("--f-true", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7])
    ap.add_argument("--f-sdps", type=float, default=0.0)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    run_closure(
        args.npz,
        args.outdir,
        cut=args.cut,
        sel=args.sel,
        obs=args.obs,
        sps_label=args.sps,
        f_true_list=args.f_true,
        f_sdps=args.f_sdps,
        split_seed=args.split_seed,
    )


if __name__ == "__main__":
    main()
