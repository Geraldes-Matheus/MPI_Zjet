#!/usr/bin/env python3
"""
audit_sigeff_r152.py

Auditoria interna de consistencia para a extracao de sigma_eff (Eq. 5) e r_15/2 (Eq. 6):
  1. Verifica ponto a ponto a identidade algebrica:
         r_15/2(pT) == sigma_eff(cz2, pT) / sigma_eff(cz15, pT)
     com a mesma matriz de covariancia conjunta (e compara bootstrap pareado vs nao pareado).
  2. Analisa sub-janelas exclusivas de pT(Z): <2, 2-10, 10-15 GeV (se presentes no npz)
     e verifica a reconstrucao exata da janela cumulativa cz15 (<15 GeV).
  3. Compara track-jets (merged_sigeff.npz) vs full-jets (merged_PRL.npz opcional).
  4. Valida cobertura, sobreposicao/lacunas e monotonicidade dos bins de pTHat (HardQCD).

Uso:
  python3 -m analysis.sigma_eff_prl.src.audit_sigeff_r152 <merged_sigeff.npz> <outdir> \
      [--jet-dir DIR --partials DIR] [--prl-merged merged_PRL.npz] [--fit-pt-range 15 50]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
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

from analysis.common.io.metadata import extract_meta, validate_metadata_match
import analysis.common.statistics.bootstrap as sb
from analysis.sigma_eff_prl.src.sigma_jet_worker import count_file, partial_name


def load_jet_groups(
    jet_dir: str,
    grid: np.ndarray,
    partials_dir: Optional[str] = None,
    expected_meta: Optional[Dict[str, float]] = None,
    ignore_meta: bool = False,
    use_partial_nev: bool = False,
    args_ns: Optional[argparse.Namespace] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Carrega e valida os bins de pTHat de sigma_jet."""
    files = sorted(glob.glob(os.path.join(jet_dir, "*.hepmc.gz")))
    if not files:
        raise FileNotFoundError(f"nenhum .hepmc.gz em {jet_dir}")

    groups = defaultdict(list)
    for fp in files:
        sc = fp + ".xsec.json"
        if not os.path.exists(sc):
            continue
        with open(sc, encoding="utf-8") as jf:
            xs = json.load(jf)
        key = (xs.get("pthat_min"), xs.get("pthat_max"), xs.get("mpi"))
        groups[key].append((fp, float(xs["sigma_gen_mb"]), int(xs["n_written"])))

    if not groups:
        raise RuntimeError(f"nenhum arquivo com .xsec.json em {jet_dir}")

    mpis = {k[2] for k in groups}
    if len(mpis) > 1:
        raise ValueError(f"amostras com MPI misturado nos sidecars: {mpis}")

    sorted_keys = sorted(groups, key=lambda k: (k[0] is None, k[0] if k[0] is not None else 0))
    # Checar sobreposicao ou lacunas entre bins de pTHat
    bin_bounds = []
    for k in sorted_keys:
        if k[0] is not None and k[1] is not None:
            hi = float("inf") if float(k[1]) <= 0 else float(k[1])
            bin_bounds.append((float(k[0]), hi))
    bin_warnings: List[str] = []
    for (lo1, hi1), (lo2, hi2) in zip(bin_bounds, bin_bounds[1:]):
        if lo2 < hi1:
            raise ValueError(f"bins de pTHat sobrepostos: [{lo1}, {hi1}) e [{lo2}, {hi2})")
        if lo2 > hi1:
            bin_warnings.append(f"lacuna entre bins [{lo1}, {hi1}) e [{lo2}, {hi2})")

    n_thr = len(grid)
    sig_above = np.zeros(n_thr)
    var_above = np.zeros(n_thr)
    jet_groups: List[Dict[str, Any]] = []
    bin_report: List[Dict[str, Any]] = []

    for key in sorted_keys:
        items = groups[key]
        N = 0
        S1 = np.zeros(n_thr)
        S2 = np.zeros(n_thr)
        Sf: List[np.ndarray] = []
        Nf: List[float] = []
        for fp, _, nw in items:
            if partials_dir:
                pf = os.path.join(partials_dir, partial_name(fp))
                if not os.path.exists(pf):
                    raise FileNotFoundError(f"parcial ausente: {pf}")
                with np.load(pf) as d:
                    if len(d["grid"]) != n_thr or not np.allclose(d["grid"], grid):
                        raise ValueError(f"grade de {pf} difere do npz")
                    if expected_meta and not ignore_meta:
                        for nm, mval in expected_meta.items():
                            got = float(np.asarray(d[nm]).ravel()[0]) if nm in d.files else None
                            if got is not None and not np.isclose(got, mval):
                                raise ValueError(f"{nm} em {pf} ({got}) != {mval}")
                    a1, a2, nev = d["S1"], d["S2"], int(np.asarray(d["n_events"]).ravel()[0])
                n_eff = nev if use_partial_nev else nw
            else:
                if args_ns is None:
                    raise RuntimeError("args_ns necessario quando --partials nao e' fornecido")
                a1, a2, nev = count_file(fp, args_ns)
                n_eff = nev if use_partial_nev else nw
            N += n_eff
            S1 += a1
            S2 += a2
            Sf.append(np.asarray(a1, float))
            Nf.append(float(n_eff))

        sig_b = sum(n * s for _, s, n in items) / sum(n for _, _, n in items)
        w = sig_b / N
        contrib = w * S1
        sig_above += contrib
        var_above += (w ** 2) * S2
        jet_groups.append(dict(sigma_b=sig_b, S1=np.array(Sf), N=np.array(Nf)))
        bin_report.append(
            {
                "pthat_min": key[0],
                "pthat_max": key[1],
                "mpi": key[2],
                "n_files": len(items),
                "n_events": int(N),
                "sigma_b_mb": float(sig_b),
                "contrib_mb": contrib.tolist(),
                "warnings": bin_warnings,
            }
        )

    return sig_above, np.sqrt(var_above), jet_groups, bin_report


def check_subwindows_reconstruction(data: Any) -> Optional[Dict[str, Any]]:
    """Verifica a reconstrucao de cz15 a partir das sub-janelas exclusivas (<2, 2-10, 10-15)."""
    needed = ("cz2", "cz2_10", "cz10_15", "cz15")
    if not all(f"on_ptz_{c}_norm" in data.files for c in needed):
        return None

    out: Dict[str, Any] = {"windows": {}}
    n_pure_map = {}
    norm_on = {}
    norm_off = {}
    for c in needed:
        non = float(np.asarray(data[f"on_ptz_{c}_norm"]).ravel()[0])
        noff = float(np.asarray(data[f"off_ptz_{c}_norm"]).ravel()[0])
        son = np.asarray(data[f"on_njets_above_{c}_sumw"], float)
        soff = np.asarray(data[f"off_njets_above_{c}_sumw"], float)
        npure = son / non - soff / noff
        norm_on[c] = non
        norm_off[c] = noff
        n_pure_map[c] = npure
        out["windows"][c] = {
            "norm_on": non,
            "norm_off": noff,
            "n_pure": npure.tolist(),
        }

    # Reconstruir cz15 a partir das 3 janelas exclusivas
    son_rec = sum(np.asarray(data[f"on_njets_above_{c}_sumw"], float) for c in ("cz2", "cz2_10", "cz10_15"))
    soff_rec = sum(np.asarray(data[f"off_njets_above_{c}_sumw"], float) for c in ("cz2", "cz2_10", "cz10_15"))
    non_rec = sum(norm_on[c] for c in ("cz2", "cz2_10", "cz10_15"))
    noff_rec = sum(norm_off[c] for c in ("cz2", "cz2_10", "cz10_15"))
    npure_rec = son_rec / non_rec - soff_rec / noff_rec

    max_rel_diff = float(
        np.nanmax(
            np.abs(npure_rec - n_pure_map["cz15"]) / np.maximum(np.abs(n_pure_map["cz15"]), 1e-15)
        )
    )
    out["cz15_norm_rel_diff_on"] = abs(non_rec - norm_on["cz15"]) / max(abs(norm_on["cz15"]), 1e-15)
    out["cz15_norm_rel_diff_off"] = abs(noff_rec - norm_off["cz15"]) / max(abs(norm_off["cz15"]), 1e-15)
    out["cz15_npure_max_rel_diff"] = max_rel_diff
    return out


def run_audit(
    merged_path: str,
    outdir: str,
    jet_dir: Optional[str] = None,
    partials_dir: Optional[str] = None,
    prl_merged_path: Optional[str] = None,
    fit_pt_range: Sequence[float] = (15.0, 50.0),
    nboot: int = 2000,
    seed: int = 1,
    paired: Optional[bool] = None,
    area_sub: bool = True,
    jet_r: float = 0.4,
    jet_y_max: float = 2.0,
    jet_rap: bool = True,
    ignore_meta: bool = False,
) -> Dict[str, Any]:
    os.makedirs(outdir, exist_ok=True)
    with np.load(merged_path) as data:
        grid = np.asarray(data["bins_njets_above"], float)
        on = {
            "S2": sb.load_z_jobs_npz(data, "on", "cz2")[0],
            "N2": sb.load_z_jobs_npz(data, "on", "cz2")[1],
            "S15": sb.load_z_jobs_npz(data, "on", "cz15")[0],
            "N15": sb.load_z_jobs_npz(data, "on", "cz15")[1],
        }
        off = {
            "S2": sb.load_z_jobs_npz(data, "off", "cz2")[0],
            "N2": sb.load_z_jobs_npz(data, "off", "cz2")[1],
            "S15": sb.load_z_jobs_npz(data, "off", "cz15")[0],
            "N15": sb.load_z_jobs_npz(data, "off", "cz15")[1],
        }
        id_on = sb.load_z_job_ids_npz(data, "on")
        id_off = sb.load_z_job_ids_npz(data, "off")
        subwin = check_subwindows_reconstruction(data)
        metas = extract_meta(data)

    use_paired = False
    boot_mode = "unpaired"
    if paired is False:
        use_paired = False
    elif id_on is not None and id_off is not None:
        on_al, off_al, common_ids = sb.align_paired_arrays(
            [on["S2"], on["N2"], on["S15"], on["N15"]],
            [off["S2"], off["N2"], off["S15"], off["N15"]],
            id_on,
            id_off,
        )
        on = {"S2": on_al[0], "N2": on_al[1], "S15": on_al[2], "N15": on_al[3]}
        off = {"S2": off_al[0], "N2": off_al[1], "S15": off_al[2], "N15": off_al[3]}
        use_paired = True
        boot_mode = f"paired_by_global_id (N={len(common_ids)})"
    elif paired is True:
        sb.align_paired_arrays(
            [on["S2"], on["N2"], on["S15"], on["N15"]],
            [off["S2"], off["N2"], off["S15"], off["N15"]],
            None,
            None,
        )
        use_paired = True
        boot_mode = f"paired_by_index (N={len(on['N2'])})"

    # Se jet_dir nao for fornecido, cria um grupo sintetico unitario apenas para testar a identidade algebrica
    if jet_dir:
        expected_meta = None
        if metas:
            expected_meta = dict(
                jet_r=jet_r,
                jet_y_max=jet_y_max,
                use_rap=float(jet_rap),
                area_sub=float(area_sub),
            )
            validate_metadata_match(metas, expected_meta, expected_meta.keys(), ignore=ignore_meta)
        sig_above, e_sig, jet_groups, bin_report = load_jet_groups(
            jet_dir, grid, partials_dir=partials_dir, expected_meta=expected_meta, ignore_meta=ignore_meta
        )
        has_real_jet = True
    else:
        n_jobs_dummy = max(len(on["N2"]), 10)
        jet_groups = [
            dict(
                sigma_b=1.0,
                S1=np.ones((n_jobs_dummy, len(grid)), dtype=float),
                N=np.ones(n_jobs_dummy, dtype=float),
            )
        ]
        sig_above = np.ones(len(grid), dtype=float)
        e_sig = np.zeros(len(grid), dtype=float)
        bin_report = []
        has_real_jet = False

    seff2, seff15, r152, b_s2, b_s15, b_r, b_ratio = sb.bootstrap_sigeff_and_r152_joint(
        on, off, jet_groups, B=nboot, seed=seed, paired=use_paired
    )
    # Tambem computa versao nao pareada para quantificar efeito da correlacao ON/OFF
    _, _, _, b_s2_unp, b_s15_unp, b_r_unp, _ = sb.bootstrap_sigeff_and_r152_joint(
        on, off, jet_groups, B=nboot, seed=seed, paired=False
    )

    valid_id = np.isfinite(r152) & np.isfinite(seff2) & np.isfinite(seff15) & (seff15 > 0)
    ratio_point = np.where(valid_id, seff2 / seff15, np.nan)
    max_identity_diff = float(np.nanmax(np.abs(ratio_point[valid_id] - r152[valid_id]))) if np.any(valid_id) else float("nan")
    max_boot_diff = float(np.nanmax(np.abs(b_ratio - b_r)))

    lo, hi = float(fit_pt_range[0]), float(fit_pt_range[1])
    sel = np.where((grid >= lo) & (grid <= hi) & valid_id)[0]
    gls_summary: Dict[str, Any] = {}
    if len(sel) >= 2:
        C2, nv2 = sb.cov_from_boot(b_s2, sel)
        C15, nv15 = sb.cov_from_boot(b_s15, sel)
        Cr, nvr = sb.cov_from_boot(b_r, sel)
        Cdiff, nvd = sb.cov_from_boot(b_s2 - b_s15, sel)
        m2, em2, c2_2, nd2 = sb.gls_const(seff2[sel], C2)
        m15, em15, c2_15, nd15 = sb.gls_const(seff15[sel], C15)
        mr, emr, _, _ = sb.gls_const(r152[sel], Cr)
        chi2_r1, nd_r1 = sb.chi2_vs_value(r152[sel], Cr, 1.0)
        chi2_eq, nd_eq = sb.chi2_vs_value((seff2 - seff15)[sel], Cdiff, 0.0)
        gls_summary = {
            "range_gev": [lo, hi],
            "seff_cz2": {"mean": m2, "err": em2, "chi2": c2_2, "ndof": nd2},
            "seff_cz15": {"mean": m15, "err": em15, "chi2": c2_15, "ndof": nd15},
            "r152": {"mean": mr, "err": emr, "chi2_vs_1": chi2_r1, "ndof_r1": nd_r1},
            "ratio_of_gls_means": float(m2 / m15) if m15 > 0 else float("nan"),
            "chi2_seff2_eq_seff15": chi2_eq,
            "ndof_seff2_eq_seff15": nd_eq,
            "nvalid": {"cz2": nv2, "cz15": nv15, "r152": nvr, "diff": nvd},
        }

    # Comparacao track-jets vs full-jets (PRL Fig. 4)
    prl_cmp = None
    if prl_merged_path and os.path.exists(prl_merged_path):
        with np.load(prl_merged_path) as pd:
            if "fig4_ptmin_grid" in pd.files and "fig4_cum_sumw" in pd.files:
                g_full = np.asarray(pd["fig4_ptmin_grid"], float)
                # calcular r15/2 full se disponivel
                if all(k in pd.files for k in ("on_fig4_cum_sumw", "off_fig4_cum_sumw")):
                    n2_f = np.asarray(pd["on_fig3_cum_sumw"], float) / float(pd["on_norm_fig3"][0]) - np.asarray(pd["off_fig3_cum_sumw"], float) / float(pd["off_norm_fig3"][0])
                    n15_f = np.asarray(pd["on_fig4_cum_sumw"], float) / float(pd["on_norm_fig4"][0]) - np.asarray(pd["off_fig4_cum_sumw"], float) / float(pd["off_norm_fig4"][0])
                    r_full = np.where(n2_f > 0, n15_f / n2_f, np.nan)
                    rows = []
                    for i, pt in enumerate(grid):
                        idx = np.where(np.isclose(g_full, pt))[0]
                        if len(idx):
                            j = int(idx[0])
                            rows.append({"pt_min": float(pt), "r_track": float(r152[i]), "r_full": float(r_full[j])})
                    prl_cmp = rows

    report = {
        "bootstrap_mode": boot_mode,
        "has_real_jet_sigma": has_real_jet,
        "grid": grid.tolist(),
        "identity_check": {
            "max_abs_point_diff": max_identity_diff,
            "max_abs_boot_diff": max_boot_diff,
        },
        "point_by_point": [
            {
                "pt_min": float(grid[i]),
                "sigma_eff_cz2": float(seff2[i]),
                "err_cz2_boot": float(np.nanstd(b_s2[:, i], ddof=1)),
                "err_cz2_unpaired": float(np.nanstd(b_s2_unp[:, i], ddof=1)),
                "sigma_eff_cz15": float(seff15[i]),
                "err_cz15_boot": float(np.nanstd(b_s15[:, i], ddof=1)),
                "err_cz15_unpaired": float(np.nanstd(b_s15_unp[:, i], ddof=1)),
                "ratio_seff": float(ratio_point[i]),
                "r152": float(r152[i]),
                "err_r152_boot": float(np.nanstd(b_r[:, i], ddof=1)),
                "err_r152_unpaired": float(np.nanstd(b_r_unp[:, i], ddof=1)),
            }
            for i in range(len(grid))
        ],
        "gls_summary": gls_summary,
        "subwindows_ptz": subwin,
        "prl_track_vs_full": prl_cmp,
        "hardqcd_bins": bin_report,
    }

    with open(os.path.join(outdir, "audit_sigeff_r152.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    lines = [
        f"=== Auditoria Eq. (5) vs r_15/2 | bootstrap={boot_mode} ===",
        f"Identidade algebrica max|sigma_eff(cz2)/sigma_eff(cz15) - r_15/2| = {max_identity_diff:.3e} (boot: {max_boot_diff:.3e})",
        "",
        f"{'pt_min':>7s} {'seff_2':>9s} {'e_pair':>8s} {'e_unp':>8s} {'seff_15':>9s} {'e_pair':>8s} {'r_15/2':>8s} {'e_r':>7s}",
    ]
    for row in report["point_by_point"]:
        lines.append(
            f"{row['pt_min']:7.1f} {row['sigma_eff_cz2']:9.3f} {row['err_cz2_boot']:8.3f} {row['err_cz2_unpaired']:8.3f} "
            f"{row['sigma_eff_cz15']:9.3f} {row['err_cz15_boot']:8.3f} {row['r152']:8.3f} {row['err_r152_boot']:7.3f}"
        )
    if gls_summary:
        lines += [
            "",
            f"GLS [{lo:g}-{hi:g} GeV]: cz2={gls_summary['seff_cz2']['mean']:.3f}+/-{gls_summary['seff_cz2']['err']:.3f} mb, "
            f"cz15={gls_summary['seff_cz15']['mean']:.3f}+/-{gls_summary['seff_cz15']['err']:.3f} mb, "
            f"ratio_GLS={gls_summary['ratio_of_gls_means']:.4f}",
            f"chi2(r_15/2 = 1) = {gls_summary['r152']['chi2_vs_1']:.2f}/{gls_summary['r152']['ndof_r1']}",
            f"chi2(seff_2 == seff_15) = {gls_summary['chi2_seff2_eq_seff15']:.2f}/{gls_summary['ndof_seff2_eq_seff15']}",
        ]
    if subwin:
        lines += [
            "",
            f"Sub-janelas exclusivas de pT(Z) -> reconstrucao de cz15: max_rel_diff(<n>_pure) = {subwin['cz15_npure_max_rel_diff']:.3e}",
        ]
    with open(os.path.join(outdir, "audit_sigeff_r152.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Plot resumo
    er_boot = np.nanstd(b_r, axis=0, ddof=1)
    ok = np.isfinite(r152) & np.isfinite(ratio_point)
    if np.any(ok):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        ax1.errorbar(grid[ok], r152[ok], yerr=er_boot[ok], fmt="o", color="k", label=r"$r_{15/2}$")
        ax1.plot(grid[ok], ratio_point[ok], "r--", label=r"$\sigma_{\mathrm{eff}}^{cz2}/\sigma_{\mathrm{eff}}^{cz15}$")
        ax1.axhline(1.0, color="0.5", ls=":")
        ax1.set_xlabel(r"$p_{tj,\min}$ [GeV]")
        ax1.set_ylabel(r"$r_{15/2}$")
        ax1.legend(frameon=False)
        ax1.grid(alpha=0.3)

        if has_real_jet:
            e2b = np.nanstd(b_s2, axis=0, ddof=1)
            e15b = np.nanstd(b_s15, axis=0, ddof=1)
            ax2.errorbar(grid[ok], seff2[ok], yerr=e2b[ok], fmt="o-", label=r"$C_Z=2$ GeV")
            ax2.errorbar(grid[ok], seff15[ok], yerr=e15b[ok], fmt="s-", label=r"$C_Z=15$ GeV")
            ax2.set_ylabel(r"$\sigma_{\mathrm{eff}}$ [mb]")
            ax2.set_xlabel(r"$p_{tj,\min}$ [GeV]")
            ax2.legend(frameon=False)
            ax2.grid(alpha=0.3)
        else:
            ax2.axis("off")
        fig.savefig(os.path.join(outdir, "audit_sigeff_r152.png"), dpi=150)
        plt.close(fig)

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Auditoria Eq. (5) vs r_15/2 e sub-janelas pT(Z)")
    ap.add_argument("merged")
    ap.add_argument("outdir")
    ap.add_argument("--jet-dir", default=None)
    ap.add_argument("--partials", default=None)
    ap.add_argument("--prl-merged", default=None)
    ap.add_argument("--fit-pt-range", type=float, nargs=2, default=[15.0, 50.0])
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--paired", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--area-sub", action="store_true")
    ap.add_argument("--jet-r", type=float, default=0.4)
    ap.add_argument("--jet-y-max", type=float, default=2.0)
    ap.add_argument("--jet-rap", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ignore-meta", action="store_true")
    args = ap.parse_args()

    run_audit(
        args.merged,
        args.outdir,
        jet_dir=args.jet_dir,
        partials_dir=args.partials,
        prl_merged_path=args.prl_merged,
        fit_pt_range=args.fit_pt_range,
        nboot=args.nboot,
        seed=args.seed,
        paired=args.paired,
        area_sub=args.area_sub,
        jet_r=args.jet_r,
        jet_y_max=args.jet_y_max,
        jet_rap=args.jet_rap,
        ignore_meta=args.ignore_meta,
    )


if __name__ == "__main__":
    main()
