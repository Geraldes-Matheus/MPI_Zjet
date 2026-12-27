"""Testes unitarios sinteticos da Onda 1 (fit_fdps, wave1_diagnostics, truth_scan_and_clf, models_and_injections)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from analysis.common.io.onoff_common import EDGES, NB, NJMAX, THR
from analysis.dps_template_fit.src.closure_test import StackJobs
from analysis.dps_template_fit.src.fit_fdps import Jobs, run_one
from analysis.dps_template_fit.src.wave1_diagnostics_plots import check_camp007_vs_camp008_drift, run_wave1_diagnostics
from analysis.dps_template_fit.src.wave1_models_and_injections import (
    _extract_shape_jk,
    _keep_indices,
    _run_block3_physical_injections,
    build_pseudo_on_v2,
    extract_real_diff_mpi_shape,
    fit_model_0_or_a,
    fit_model_b,
    fit_model_c,
    fit_rate_b_direct,
    run_2d_rest_bias_scan,
    run_wave1_models_and_injections,
)
from mc_generation.pythia8.src.sps_to_npz import convert_truth_to_npz
from analysis.dps_template_fit.src.wave1_truth_scan_and_clf import (
    _neff_traffic_light,
    load_truth_jobs,
    run_part_a_fthr_scan,
    run_part_b_classifier,
)


def _make_synthetic_wave1_npz(npz_path: str, n_on: int = 24, n_mix: int = 20, n_truth: int = 18) -> None:
    rng = np.random.default_rng(12345)
    cuts = ("incl", "cz20", "cz10", "cz5", "cz2")
    p_sps = {
        "dptrel": np.array([0.24, 0.21, 0.17, 0.13, 0.09, 0.06, 0.04, 0.03, 0.02, 0.01]),
        "ds": np.array([0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.13, 0.14, 0.15, 0.15]),
        "dphijj": np.full(NB, 1.0 / NB),
    }
    p_sdps = {
        "dptrel": np.array([0.10, 0.12, 0.14, 0.14, 0.13, 0.11, 0.09, 0.07, 0.06, 0.04]),
        "ds": np.array([0.07, 0.08, 0.09, 0.10, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11]),
        "dphijj": np.linspace(0.05, 0.15, NB) / np.linspace(0.05, 0.15, NB).sum(),
    }
    p_mix = {
        "dptrel": np.array([0.02, 0.03, 0.04, 0.06, 0.08, 0.11, 0.13, 0.16, 0.18, 0.19]),
        "ds": np.full(NB, 1.0 / NB),
        "dphijj": np.linspace(0.03, 0.17, NB) / np.linspace(0.03, 0.17, NB).sum(),
    }

    save = {f"edge_{o}": EDGES[o] for o in ("dptrel", "ds", "dphijj")}
    save["thr_grid"] = THR

    def mk_stack(n_jobs: int, kind: str, w_scale: float = 1.0):
        stk = {}
        for c in cuts:
            nz_val = 2000.0 * w_scale
            stk[f"nz_{c}"] = np.tile([nz_val, nz_val * w_scale, 2000.0], (n_jobs, 1))
            if kind == "mix":
                stk[f"nz0_{c}"] = np.tile([nz_val, nz_val * w_scale, 2000.0], (n_jobs, 1))
            nj = np.zeros((n_jobs, 2, NJMAX + 1))
            if kind in ("off", "on", "sps", "sps01"):
                nj[:, 0, 0] = 1750.0 * w_scale
                nj[:, 1, 0] = 1750.0 * w_scale ** 2
                nj[:, 0, 1] = 120.0 * w_scale
                nj[:, 1, 1] = 120.0 * w_scale ** 2
            nev = {"off": 110, "sps": 80, "sdps": 30, "dpstruth": 60, "sps01": 110, "mix": 250, "on": 170}[kind]
            nj[:, 0, 2] = nev * w_scale
            nj[:, 1, 2] = nev * w_scale ** 2
            stk[f"nj_{c}"] = nj
            for s in ("eq2", "ge2"):
                for o in ("dptrel", "ds", "dphijj"):
                    if kind == "on":
                        probs = 0.50 * p_sps[o] + 0.15 * p_sdps[o] + 0.35 * p_mix[o]
                    elif kind == "sps01":
                        probs = 0.7272727 * p_sps[o] + 0.2727273 * p_sdps[o]
                    elif kind in ("off", "sps"):
                        probs = p_sps[o]
                    elif kind == "sdps":
                        probs = p_sdps[o]
                    else:
                        probs = p_mix[o]
                    h = np.zeros((n_jobs, 2, NB + 2))
                    for j in range(n_jobs):
                        cnt = rng.multinomial(nev, probs).astype(float)
                        if kind == "sps" and j == 0:
                            # Injeta um peso negativo controlado em job 0
                            cnt[0] -= 2.0
                        h[j, 0, 1:-1] = cnt * w_scale
                        h[j, 1, 1:-1] = np.abs(cnt) * w_scale ** 2
                    stk[f"h_{o}_{s}_{c}"] = h
        return stk

    for lab, njb, ws in (
        ("on", n_on, 1.0),
        ("off", n_on, 1.0),
        ("mix", n_mix, 1.0),
        ("sps", n_truth, 100.0),
        ("sdps", n_truth, 100.0),
        ("sps01", n_truth, 100.0),
        ("dpstruth", n_truth, 100.0),
    ):
        for k, v in mk_stack(njb, lab, w_scale=ws).items():
            save[f"{lab}__{k}"] = v
    np.savez(npz_path, **save)


def _make_synthetic_truth_dir(tdir: str, n_jobs: int = 10) -> None:
    rng = np.random.default_rng(777)
    os.makedirs(tdir, exist_ok=True)
    for j in range(n_jobs):
        pref = os.path.join(tdir, f"truth_p{j}")
        tj = {
            "cuts": ["incl", "cz20", "cz10", "cz5", "cz2"],
            "nz_w": [1000.0, 400.0, 200.0, 100.0, 50.0],
            "nz_w2": [1000.0, 400.0, 200.0, 100.0, 50.0],
            "nz_n": [500, 200, 100, 50, 25],
            "n0_w": [800.0, 320.0, 160.0, 80.0, 40.0],
            "n0_w2": [800.0, 320.0, 160.0, 80.0, 40.0],
            "n1_w": [100.0, 40.0, 20.0, 10.0, 5.0],
            "n1_w2": [100.0, 40.0, 20.0, 10.0, 5.0],
        }
        with open(pref + ".truth.json", "w", encoding="utf-8") as fh:
            json.dump(tj, fh)

        rows = []
        for _ in range(120):
            cat = rng.choice([0, 1, 2], p=[0.50, 0.20, 0.30])
            w = float(rng.choice([2.0, 2.0, 2.0, -1.0]))
            ptz = float(rng.uniform(0.1, 18.0))
            nj = int(rng.choice([2, 2, 3]))
            if cat == 0:
                f1, f2 = float(rng.uniform(0.0, 0.25)), float(rng.uniform(0.0, 0.25))
                dpt, ds, dphi = float(rng.beta(1.5, 4.0)), float(rng.uniform(1.5, 3.14)), float(rng.uniform(1.5, 3.14))
            elif cat == 1:
                f1, f2 = float(rng.uniform(0.65, 0.95)), float(rng.uniform(0.0, 0.3))
                dpt, ds, dphi = float(rng.beta(2.5, 2.5)), float(rng.uniform(0.5, 3.14)), float(rng.uniform(0.5, 3.14))
            else:
                f1, f2 = float(rng.uniform(0.70, 0.98)), float(rng.uniform(0.70, 0.98))
                dpt, ds, dphi = float(rng.beta(4.5, 1.5)), float(rng.uniform(0.05, 2.6)), float(rng.uniform(0.2, 3.14))
            rows.append([w, ptz, nj, f1 * 1.1, f2 * 1.1, f1, f2, cat, 25.0 if cat > 0 else 0.0, dpt, ds, dphi])
        np.savetxt(pref + ".cat.txt", np.array(rows))


class TestWave1ValidationSuite(unittest.TestCase):
    def test_fit_fdps_truth_includes_sdps_and_scale_invariant_jk(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.npz")
            _make_synthetic_wave1_npz(p1)
            with np.load(p1) as d1:
                labs1 = {l: Jobs(d1, l) for l in ("on", "off", "mix", "sps", "sdps", "sps01", "dpstruth")}
                res1 = run_one(d1, labs1, "cz2", "eq2", ["dptrel", "ds"], "sps01", tmp, plot=False)
            tr = res1["truth"]
            self.assertTrue(tr["sdps_included_in_denom"])
            # 60 / (80 + 30 + 60) = 60 / 170 = 0.35294 (antes dava 60/(80+60)=0.4286!)
            self.assertAlmostEqual(tr["f_cDPS_true"], 60.0 / 170.0, places=3)
            self.assertAlmostEqual(tr["f_sDPS_true"], 30.0 / 170.0, places=3)
            self.assertAlmostEqual(tr["f_DPS_tot_true"], 90.0 / 170.0, places=3)
            self.assertAlmostEqual(tr["alpha_true"], 30.0 / 90.0, places=3)
            # Erro JK > 0 (e como os valores por job sao identicos aqui, JK ~ 0, mas NAO binomial!)
            self.assertTrue(np.isfinite(tr["err_cDPS_jk"]))
            self.assertLess(tr["err_cDPS_jk"], 1e-10)

    def test_build_pseudo_on_v2_conservation_neg_weights_and_incl_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.npz")
            _make_synthetic_wave1_npz(p1, n_on=20, n_mix=16, n_truth=18)
            with np.load(p1) as d:
                sps_j = Jobs(d, "sps")
                sdps_j = Jobs(d, "sdps")
                mix_j = Jobs(d, "mix")
            sps_b = StackJobs({k: v[:9] for k, v in sps_j.stk.items()})
            sdps_b = StackJobs({k: v[:9] for k, v in sdps_j.stk.items()})
            mix_b = StackJobs({k: v[:8] for k, v in mix_j.stk.items()})

            pseudo, seff_t, f0_fin, info = build_pseudo_on_v2(
                sps_b, mix_b, "cz2", "eq2", f_cdps=0.30, sdps_b=sdps_b, f_sdps=0.10, bg_is_sps_from_on=False,
            )
            self.assertEqual(info["j_eff"], 8)
            # Conservacao exata sum(nj) == nz
            np.testing.assert_allclose(pseudo.tot["nj_cz2"][0].sum(), pseudo.tot["nz_cz2"][0], rtol=1e-12)
            self.assertGreater(f0_fin, 0.0)
            self.assertLess(f0_fin, 1.0)
            self.assertGreater(seff_t, 0.0)
            # Peso negativo preservado em job 0 (nao zerado por norm_corr!)
            self.assertTrue(np.all(np.isfinite(pseudo.stk["h_dptrel_eq2_cz2"])))

            with self.assertRaises(ValueError):
                run_wave1_models_and_injections(p1, os.path.join(tmp, "out"), cuts=("incl",))

    def test_noiseless_recovery_models_a_b_c_and_closed_form_delta_a(self):
        rng = np.random.default_rng(99)
        nb = 10
        p0 = np.array([0.30, 0.22, 0.16, 0.11, 0.08, 0.05, 0.03, 0.02, 0.02, 0.01])
        p1 = np.array([0.08, 0.10, 0.12, 0.14, 0.14, 0.12, 0.10, 0.08, 0.07, 0.05])
        pm = np.array([0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.18, 0.20])
        keep = np.arange(nb - 1)
        C_id = 1e-5 * np.eye(nb)
        C0 = np.zeros((nb, nb))

        # Modelo B sem ruido: f_DPS=0.40, alpha=0.25 => w0=0.60, w1=0.10, w2=0.30
        pon = 0.60 * p0 + 0.10 * p1 + 0.30 * pm
        rB = fit_model_b(pon, C_id, p0, C_id, p1, C_id, C0, pm, C_id, keep, f0=0.9, T=0.5, r_on=0.05, alpha_mc=0.25)
        self.assertAlmostEqual(rB["fixed_alpha"]["f_dps"], 0.40, places=4)
        self.assertAlmostEqual(rB["nuisance_profiled"]["rel_35pct"]["f_dps"], 0.40, places=3)

        # Modelo C sem ruido: recupera (f1=0.10, f2=0.30) com chi2 ~ 0
        rC = fit_model_c(pon, C_id, p0, C_id, p1, C_id, C0, pm, C_id, keep, f0=0.9, T=0.5, r_on=0.05)
        self.assertAlmostEqual(rC["f_sdps"], 0.10, places=3)
        self.assertAlmostEqual(rC["f_cdps"], 0.30, places=3)
        self.assertLess(rC["chi2"], 1e-4)

        # Modelo C na fronteira (f1=0) ativa flag on_boundary
        pon_b = 0.70 * p0 + 0.30 * pm
        rC_b = fit_model_c(pon_b, C_id, p0, C_id, p1, C_id, C0, pm, C_id, keep, f0=0.9, T=0.5, r_on=0.05)
        self.assertTrue(rC_b["on_boundary"])

        # Formula fechada delta_A = -x/(1+x) quando sigma_eff^true (12) != sigma_eff^MC (20)
        # sps01 congelado com R_alpha = 1/3 (seff_MC = 20 mb -> em 12 mb, x = (1 - 12/20)*(1/3) = 0.1333)
        R_alpha = 0.10 / 0.30  # sDPS / cDPS em MC
        seff_mc, seff_true = 20.0, 12.0
        # Em seff_true=12, sDPS cresce proporcionalmente a cDPS? No Modelo A sps01 congela sDPS/SPS a 20 mb!
        f0, T, r0 = 0.9, 0.5, 0.03
        r_cdps = (f0 * T) / seff_true
        r_sdps_true = R_alpha * r_cdps
        r_sdps_mc_frozen = R_alpha * ((f0 * T) / seff_mc)
        # Em rate/forma ideal com taxa reduzida: excesso medido acima de sps01 = r_cdps + (r_sdps_true - r_sdps_mc_frozen)
        x = (1.0 - seff_true / seff_mc) * R_alpha
        delta_A_pred = -x / (1.0 + x)
        seff_A_ideal = (f0 * T) / (r_cdps + r_sdps_true - r_sdps_mc_frozen)
        self.assertAlmostEqual(seff_A_ideal / seff_true - 1.0, delta_A_pred, places=10)

    def test_truth_scan_paired_deltas_neff_light_and_5fold_cv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = os.path.join(tmp, "truth")
            _make_synthetic_truth_dir(tdir, n_jobs=10)
            d_obj = load_truth_jobs(tdir)
            scan = run_part_a_fthr_scan(d_obj, fthr_grid=(0.3, 0.5, 0.7), n_boot=200, seed=101)
            sl = scan["slices"]["gen"]["cz20_eq2"]
            self.assertIn("0.3", sl["paired_delta_vs_ref"])
            self.assertAlmostEqual(sum(sl["paired_delta_vs_ref"]["0.3"]["delta"]), 0.0, places=10)

            # Semaforo N_eff: soma negativa -> RED
            tl_red = _neff_traffic_light(np.array([10.0, -2.0]), np.array([10.0, 4.0]))
            self.assertEqual(tl_red["status"], "RED")

            # Classificador C-reduzido (5-fold CV sem vazamento, AUC > 0.6 em dados sinteticos separaveis)
            clf = run_part_b_classifier(d_obj, fthr=0.5)
            self.assertIn("C2a_fisher_lda", clf["models"])
            self.assertGreater(clf["models"]["C2a_fisher_lda"]["incl"]["auc_cat2_vs_01"], 0.65)

    def test_diagnostics_plots_smoke_no_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_p = os.path.join(tmp, "m.npz")
            tdir = os.path.join(tmp, "truth")
            _make_synthetic_wave1_npz(npz_p)
            _make_synthetic_truth_dir(tdir, n_jobs=5)
            summ = run_wave1_diagnostics(npz_p, os.path.join(tmp, "diag"), truth_dir=tdir, make_plots=False)
            self.assertIn("1_neff_and_neg_weights", summ["checks"])
            self.assertIn("2_truth_eq2_vs_ge2_and_spikes", summ["checks"])
            self.assertIn("3_z_plus_1j_and_mix_sdps_readiness", summ["checks"])
            self.assertIn("4_camp007_vs_camp008_drift", summ["checks"])
            self.assertIn("5_mix_vs_onoff_file_overlap", summ["checks"])

    def test_peelle_irls_invariance_under_inflated_c11(self):
        """IRLS em Modelo B nao sofre vies de Peelle mesmo com C11 artificialmente inflada."""
        nb = 10
        p0 = np.array([0.30, 0.22, 0.16, 0.11, 0.08, 0.05, 0.03, 0.02, 0.02, 0.01])
        p1 = np.array([0.08, 0.10, 0.12, 0.14, 0.14, 0.12, 0.10, 0.08, 0.07, 0.05])
        pm = np.array([0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.18, 0.20])
        keep = np.arange(nb - 1)
        C_id = 1e-5 * np.eye(nb)
        C11_huge = 1e-1 * np.eye(nb)  # 10000x maior -> Peelle puxaria f_dps para cima sem IRLS
        pon = 0.60 * p0 + 0.10 * p1 + 0.30 * pm
        rB = fit_model_b(pon, C_id, p0, C_id, p1, C11_huge, np.zeros((nb, nb)), pm, C_id, keep, f0=0.9, T=0.5, r_on=0.05, alpha_mc=0.25)
        self.assertAlmostEqual(rB["fixed_alpha"]["f_dps"], 0.40, places=4)
        self.assertAlmostEqual(rB["nuisance_profiled"]["rel_35pct"]["f_dps"], 0.40, places=4)

    def test_fit_rate_b_direct_propagates_cov_sps_sdps(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.npz")
            _make_synthetic_wave1_npz(p1, n_on=24, n_mix=20, n_truth=18)
            with np.load(p1) as d:
                labs = {l: Jobs(d, l) for l in ("on", "mix", "sps", "sdps")}
                rb = fit_rate_b_direct(labs["on"], labs["sps"], labs["sdps"], labs["mix"], "dptrel", "eq2", "cz2", alpha_mc=0.25)
                self.assertTrue(rb["cov_sps_sdps_included"])
                self.assertTrue(np.isfinite(rb["sigma_eff_cdps"]))
                self.assertGreater(rb["sigma_eff_cdps"], 0.0)

    def test_model_c_red_on_boundary_5e3_and_low_neff(self):
        nb = 10
        p0 = np.array([0.30, 0.22, 0.16, 0.11, 0.08, 0.05, 0.03, 0.02, 0.02, 0.01])
        p1 = np.array([0.08, 0.10, 0.12, 0.14, 0.14, 0.12, 0.10, 0.08, 0.07, 0.05])
        pm = np.array([0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.18, 0.20])
        keep = np.arange(nb - 1)
        C_id = 1e-5 * np.eye(nb)
        pon_b = 0.698 * p0 + 0.002 * p1 + 0.300 * pm  # f1=2e-3 < 5e-3
        rC = fit_model_c(pon_b, C_id, p0, C_id, p1, C_id, np.zeros((nb, nb)), pm, C_id, keep, f0=0.9, T=0.5, r_on=0.05)
        self.assertTrue(rC["on_boundary"])
        self.assertEqual(rC["identifiability_light"], "RED")

        # Mesmo no interior, neff_min_bin < 5 ou n_nonpos_bins > 0 forca RED
        pon_int = 0.50 * p0 + 0.20 * p1 + 0.30 * pm
        rC_low = fit_model_c(pon_int, C_id, p0, C_id, p1, C_id, np.zeros((nb, nb)), pm, C_id, keep, f0=0.9, T=0.5, r_on=0.05, neff_min_bin=3.2, n_nonpos_bins=1)
        self.assertEqual(rC_low["identifiability_light"], "RED")

    def test_block3_paired_rebin2_reports_finite_g_and_rate_b(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.npz")
            _make_synthetic_wave1_npz(p1, n_on=24, n_mix=24, n_truth=24)
            with np.load(p1) as d:
                labs = {l: Jobs(d, l) for l in ("on", "off", "mix", "sps", "sdps", "sps01", "dpstruth")}
                b3 = _run_block3_physical_injections(labs, ("cz20",), np.random.default_rng(7), n_splits_b3=2)
                self.assertTrue(b3["rebin2"])
                self.assertEqual(b3["nb_per_obs"], 5)
                l2 = b3["layer2_plausible_systematics"]["cz20"]
                self.assertTrue(np.isfinite(l2["proxy_R2_dpstruth_vs_mix"]["rateB"]["g_bias_median_pct"]))

    def test_sps_to_npz_truth_v2_22col_branches_and_cms_veto(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = os.path.join(tmp, "tv2")
            outdir = os.path.join(tmp, "out")
            br = {
                "cuts": ["incl", "cz20", "cz10", "cz5", "cz2"],
                "nz_w": [100.0, 40.0, 20.0, 10.0, 5.0],
                "nz_w2": [100.0, 40.0, 20.0, 10.0, 5.0],
                "nz_n": [100, 40, 20, 10, 5],
                "n0_w": [80.0, 32.0, 16.0, 8.0, 4.0],
                "n0_w2": [80.0, 32.0, 16.0, 8.0, 4.0],
                "n1_w": [10.0, 4.0, 2.0, 1.0, 0.5],
                "n1_w2": [10.0, 4.0, 2.0, 1.0, 0.5],
            }
            tj = {**br, "branches": {"default": br, "common_prl": br, "ak4_full": br}}
            with open(pref + ".truth.json", "w", encoding="utf-8") as fh:
                json.dump(tj, fh)

            # 22 colunas:
            # 0:w 1:ptz 2:nj 3:f1_dr 4:f2_dr 5:f1_sys 6:f2_sys 7:n_mpi_eta2 8:max_pt_mpi
            # 9:dptrel 10:ds 11:dphijj 12:pt2_mpi_eta2 13:same_mpi 14:pt3 15:f_mpi_j3 16..21:angulos
            rows = [
                [2.0, 1.5, 2, 0.1, 0.1, 0.1, 0.1, 2, 25.0, 0.2, 2.5, 2.8, 12.0, -1, 0.0, -1.0, 2.0, 1.0, 0.3, -1, -1, -1],  # pt2=12 < 20 -> nao vetado em cms_veto!
                [3.0, 1.5, 2, 0.9, 0.8, 0.9, 0.8, 2, 30.0, 0.8, 1.0, 1.5, 22.0, 1, 0.0, -1.0, 1.0, 2.0, 0.7, -1, -1, -1],   # pt2=22 >= 20 -> vetado
                [2e8, 1.5, 2, 0.1, 0.1, 0.1, 0.1, 0, 0.0,  0.2, 2.0, 2.0, 0.0, -1, 0.0, -1.0, 1.0, 2.0, 0.2, -1, -1, -1],    # spike > 1e7 ignorado
            ]
            np.savetxt(pref + ".prl.cat.txt", np.array(rows))
            summ = convert_truth_to_npz(pref, outdir, "t2", method="cms_veto", cms_pt_cut=20.0, branch="common_prl")
            self.assertEqual(summ["ncol"], 22)
            self.assertEqual(summ["n_spikes_gt_1e7"], 1)
            self.assertEqual(summ["ncat"], [1, 0, 1])

    def test_check_camp007_matches_cz2_in_list_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.npz")
            _make_synthetic_wave1_npz(p1)
            j7_path = os.path.join(tmp, "c007.json")
            with open(j7_path, "w", encoding="utf-8") as fh:
                json.dump([
                    {"cut": "cz20", "rate_fit": {"sigma_eff": 10.1, "f_dps": 0.30}},
                    {"cut": "cz2",  "rate_fit": {"sigma_eff": 14.8, "f_dps": 0.71}},
                ], fh)
            with np.load(p1) as d:
                labs = {l: Jobs(d, l) for l in ("on", "off", "mix")}
                res = check_camp007_vs_camp008_drift(labs, j7_path)
                self.assertAlmostEqual(res["camp007_rate_sigma_eff"], 14.8)
                self.assertAlmostEqual(res["camp007_rate_f_dps"], 0.71)

    def test_truth_scan_and_clf_22col_and_branch_common_prl(self):
        rng = np.random.default_rng(4242)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = os.path.join(tmp, "truth22")
            os.makedirs(tdir, exist_ok=True)
            br = {
                "cuts": ["incl", "cz20", "cz10", "cz5", "cz2"],
                "nz_w": [1000.0, 400.0, 200.0, 100.0, 50.0],
                "nz_w2": [1000.0, 400.0, 200.0, 100.0, 50.0],
                "nz_n": [500, 200, 100, 50, 25],
                "n0_w": [800.0, 320.0, 160.0, 80.0, 40.0],
                "n0_w2": [800.0, 320.0, 160.0, 80.0, 40.0],
                "n1_w": [100.0, 40.0, 20.0, 10.0, 5.0],
                "n1_w2": [100.0, 40.0, 20.0, 10.0, 5.0],
            }
            for j in range(10):
                pref = os.path.join(tdir, f"tv2_p{j}")
                with open(pref + ".truth.json", "w", encoding="utf-8") as fh:
                    json.dump({**br, "branches": {"default": br, "common_prl": br, "ak4_full": br}}, fh)
                rows = []
                for _ in range(100):
                    cat = int(rng.choice([0, 1, 2], p=[0.5, 0.2, 0.3]))
                    f1 = float(rng.uniform(0.7, 0.98) if cat >= 1 else rng.uniform(0.0, 0.2))
                    f2 = float(rng.uniform(0.7, 0.98) if cat == 2 else rng.uniform(0.0, 0.2))
                    same = int(rng.choice([1, 1, 1, 0])) if cat == 2 else -1
                    dpt = float(rng.beta(4.0, 1.5) if cat == 2 else rng.beta(1.5, 4.0))
                    ds = float(rng.uniform(0.1, 2.5) if cat == 2 else rng.uniform(1.2, 3.1))
                    dphi = float(rng.uniform(0.1, 3.1))
                    zjj = float(rng.uniform(0.5, 0.9) if cat == 2 else rng.uniform(0.1, 0.5))
                    rows.append([
                        2.0, float(rng.uniform(0.1, 18.0)), 2, f1, f2, f1, f2, cat, 25.0 if cat > 0 else 0.0,
                        dpt, ds, dphi, 22.0 if cat == 2 else 0.0, same, 0.0, -1.0,
                        float(rng.uniform(0.1, 3.1)), float(rng.uniform(0.1, 3.1)), zjj, -1.0, -1.0, -1.0,
                    ])
                np.savetxt(pref + ".prl.cat.txt", np.array(rows))

            d_obj = load_truth_jobs(tdir, branch="common_prl")
            self.assertEqual(d_obj["ncol"], 22)
            self.assertEqual(len(d_obj["rows"]), 1000)
            scan = run_part_a_fthr_scan(d_obj, fthr_grid=(0.3, 0.5, 0.7), n_boot=100, seed=11)
            self.assertIn("same_mpi_summary", scan)
            self.assertGreater(scan["same_mpi_summary"]["cz20_eq2"]["n_same"], 0)
            clf = run_part_b_classifier(d_obj, fthr=0.5)
            self.assertIn("extra_angular_auc_22col", clf)
            self.assertGreater(clf["extra_angular_auc_22col"]["lda_6features"]["incl_auc_cat2"], 0.65)

    def test_2d_rest_bias_scan_and_random_draws(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.npz")
            _make_synthetic_wave1_npz(p1, n_on=24, n_mix=24, n_truth=24)
            with np.load(p1) as d:
                labs = {l: Jobs(d, l) for l in ("on", "off", "mix", "sps", "sdps", "sps01", "dpstruth")}
                res = run_2d_rest_bias_scan(
                    labs, ("cz20",), np.random.default_rng(19),
                    n_splits_grid=1, n_random_draws=6, outdir=tmp, make_plots=False,
                )
                self.assertTrue(res["available"])
                c20 = res["by_cut"]["cz20"]["proxy_R1_synth_tps"]
                self.assertGreater(len(c20["grid_2d"]), 5)
                self.assertEqual(len(c20["random_draws"]), 6)
                self.assertIn("rateB_g_bias_pct", c20["linear_sensitivity"])
                self.assertTrue(os.path.exists(os.path.join(tmp, "rest_2d_bias_scan.json")))
                self.assertIsNone(extract_real_diff_mpi_shape(tmp, "cz20"))

    def test_build_pseudo_on_v2_raises_valueerror_on_nonpos_sdps(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.npz")
            _make_synthetic_wave1_npz(p1, n_on=12, n_mix=12, n_truth=12)
            with np.load(p1) as d:
                sps_b = Jobs(d, "sps")
                mix_b = Jobs(d, "mix")
                sdps_bad = StackJobs({k: np.zeros_like(v) for k, v in sps_b.stk.items()})
                with self.assertRaises(ValueError):
                    build_pseudo_on_v2(
                        sps_b, mix_b, "cz2", "eq2",
                        f_cdps=0.30, sdps_b=sdps_bad, f_sdps=0.05, bg_is_sps_from_on=True,
                    )
                sdps_neg = StackJobs({k: (-1.0 * v if k.startswith("nj_") else v) for k, v in sps_b.stk.items()})
                with self.assertRaises(ValueError):
                    build_pseudo_on_v2(
                        sps_b, mix_b, "cz2", "eq2",
                        f_cdps=0.30, sdps_b=sdps_neg, f_sdps=0.05, bg_is_sps_from_on=True,
                    )


if __name__ == "__main__":
    unittest.main()
