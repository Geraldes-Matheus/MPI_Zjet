"""Testes unitarios para os refinamentos do Bloco 1 (bootstrap pareado, auditoria Eq.5 vs r15/2, closure e veto Z)."""

from __future__ import annotations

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
import analysis.common.statistics.bootstrap as sb
from analysis.dps_template_fit.src.closure_test import run_closure
from analysis.sigma_eff_prl.src.audit_sigeff_r152 import check_subwindows_reconstruction, run_audit

try:
    import fastjet  # noqa: F401
    import pyhepmc  # noqa: F401
    from analysis.event_mixing.src.mix_events_worker import has_muon_jet_overlap, z_side_clean_array
    _HAS_HEPMC_FJ = True
except ImportError:
    _HAS_HEPMC_FJ = False


class TestBloco1Improvements(unittest.TestCase):
    def test_align_paired_arrays_by_global_id(self):
        id_on = np.array([30, 10, 20, 40])
        id_off = np.array([20, 40, 10])
        a_on = np.array([3.0, 1.0, 2.0, 4.0])
        a_off = np.array([20.0, 40.0, 10.0])
        on_al, off_al, common = sb.align_paired_arrays([a_on], [a_off], id_on, id_off)
        np.testing.assert_array_equal(common, np.array([10, 20, 40]))
        np.testing.assert_array_equal(on_al[0], np.array([1.0, 2.0, 4.0]))
        np.testing.assert_array_equal(off_al[0], np.array([10.0, 20.0, 40.0]))

    def test_paired_bootstrap_reflects_positive_and_negative_covariance(self):
        rng = np.random.default_rng(123)
        n_jobs = 80
        shared = rng.normal(0.0, 0.25, size=(n_jobs, 3))
        Non = np.full(n_jobs, 100.0)
        Noff = np.full(n_jobs, 100.0)
        groups = [dict(sigma_b=10.0, S1=np.full((n_jobs, 3), 100.0), N=np.full(n_jobs, 100.0))]

        # Correlacao positiva forte -> erro pareado < erro nao pareado
        Soff_pos = np.full((n_jobs, 3), 50.0) + 100.0 * shared
        Son_pos = np.full((n_jobs, 3), 100.0) + 100.0 * shared + rng.normal(0.0, 0.5, size=(n_jobs, 3))
        b_pair = sb.bootstrap_sigma_eff(Son_pos, Non, Soff_pos, Noff, groups, B=400, seed=7, paired=True)
        b_unp = sb.bootstrap_sigma_eff(Son_pos, Non, Soff_pos, Noff, groups, B=400, seed=7, paired=False)
        self.assertLess(np.nanstd(b_pair[:, 0], ddof=1), np.nanstd(b_unp[:, 0], ddof=1))

        # Correlacao negativa forte -> erro pareado > erro nao pareado
        Soff_neg = np.full((n_jobs, 3), 50.0) - 100.0 * shared
        b_pair_neg = sb.bootstrap_sigma_eff(Son_pos, Non, Soff_neg, Noff, groups, B=400, seed=7, paired=True)
        b_unp_neg = sb.bootstrap_sigma_eff(Son_pos, Non, Soff_neg, Noff, groups, B=400, seed=7, paired=False)
        self.assertGreater(np.nanstd(b_pair_neg[:, 0], ddof=1), np.nanstd(b_unp_neg[:, 0], ddof=1))

    def test_audit_identity_and_subwindows_reconstruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = os.path.join(tmp, "merged_sigeff.npz")
            outdir = os.path.join(tmp, "audit_out")
            n_jobs = 30
            grid = np.array([15.0, 20.0, 30.0, 40.0])
            rng = np.random.default_rng(5)

            # Tres janelas exclusivas: cz2, cz2_10, cz10_15 -> cz15 = soma exata
            def mk_win(n_scale, mean_val):
                n_arr = np.full(n_jobs, n_scale, dtype=float)
                s_arr = n_arr[:, None] * (mean_val + rng.normal(0.0, 0.01, size=(n_jobs, len(grid))))
                return s_arr, n_arr

            on_2, non_2 = mk_win(100.0, 0.25)
            off_2, noff_2 = mk_win(100.0, 0.05)
            on_210, non_210 = mk_win(200.0, 0.28)
            off_210, noff_210 = mk_win(200.0, 0.06)
            on_1015, non_1015 = mk_win(150.0, 0.32)
            off_1015, noff_1015 = mk_win(150.0, 0.08)

            on_15, non_15 = on_2 + on_210 + on_1015, non_2 + non_210 + non_1015
            off_15, noff_15 = off_2 + off_210 + off_1015, noff_2 + noff_210 + noff_1015

            gids = np.arange(n_jobs, dtype=np.int64)
            save = {
                "bins_njets_above": grid,
                "on_jobs_global_id": gids,
                "off_jobs_global_id": gids[::-1],  # ordem invertida para testar alinhamento por ID
            }
            for c, s_on, n_on, s_off, n_off in [
                ("cz2", on_2, non_2, off_2, noff_2),
                ("cz2_10", on_210, non_210, off_210, noff_210),
                ("cz10_15", on_1015, non_1015, off_1015, noff_1015),
                ("cz15", on_15, non_15, off_15, noff_15),
            ]:
                save[f"on_jobs_njets_above_{c}_sumw"] = s_on
                save[f"on_jobs_ptz_{c}_norm"] = n_on
                save[f"off_jobs_njets_above_{c}_sumw"] = s_off[::-1]
                save[f"off_jobs_ptz_{c}_norm"] = n_off[::-1]
                save[f"on_njets_above_{c}_sumw"] = s_on.sum(0)
                save[f"on_ptz_{c}_norm"] = np.array([n_on.sum()])
                save[f"off_njets_above_{c}_sumw"] = s_off.sum(0)
                save[f"off_ptz_{c}_norm"] = np.array([n_off.sum()])

            np.savez(npz_path, **save)
            with np.load(npz_path) as d:
                sub = check_subwindows_reconstruction(d)
            self.assertIsNotNone(sub)
            self.assertLess(sub["cz15_npure_max_rel_diff"], 1e-12)

            rep = run_audit(npz_path, outdir, fit_pt_range=(15.0, 40.0), nboot=200, seed=1)
            self.assertLess(rep["identity_check"]["max_abs_point_diff"], 1e-12)
            self.assertLess(rep["identity_check"]["max_abs_boot_diff"], 1e-12)

    def test_closure_test_disjoint_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = os.path.join(tmp, "merged_v2.npz")
            outdir = os.path.join(tmp, "closure_out")
            rng = np.random.default_rng(99)
            n_off, n_mix = 120, 80
            cut, sel = "cz2", "eq2"

            # Formas distintas entre SPS (pico em dptrel baixo, ds alto) e MIX (dptrel alto, ds uniforme)
            p_sps_dpt = np.array([0.25, 0.22, 0.18, 0.12, 0.08, 0.06, 0.04, 0.02, 0.02, 0.01])
            p_mix_dpt = np.array([0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.18, 0.20])
            p_sps_ds = np.array([0.03, 0.04, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.16, 0.17])
            p_mix_ds = np.full(NB, 1.0 / NB)

            save = {f"edge_{o}": EDGES[o] for o in ("dptrel", "ds", "dphijj")}
            save["thr_grid"] = THR

            def mk_stack(n_jobs, is_mix):
                stk = {}
                nz_val = 2000.0
                stk[f"nz_{cut}"] = np.tile([nz_val, nz_val, nz_val], (n_jobs, 1))
                if is_mix:
                    stk[f"nz0_{cut}"] = np.tile([nz_val, nz_val, nz_val], (n_jobs, 1))
                nj = np.zeros((n_jobs, 2, NJMAX + 1))
                if not is_mix:
                    nj0_counts = rng.binomial(int(nz_val), 0.9, size=n_jobs).astype(float)
                    nj[:, 0, 0] = nj0_counts
                    nj[:, 1, 0] = nj0_counts
                n_ev_arr = rng.poisson(300 if is_mix else 120, size=n_jobs)
                nj[:, 0, 2] = n_ev_arr
                nj[:, 1, 2] = n_ev_arr
                stk[f"nj_{cut}"] = nj
                for o, probs in [("dptrel", p_mix_dpt if is_mix else p_sps_dpt),
                                 ("ds", p_mix_ds if is_mix else p_sps_ds),
                                 ("dphijj", np.full(NB, 1.0 / NB))]:
                    h = np.zeros((n_jobs, 2, NB + 2))
                    for j in range(n_jobs):
                        counts = rng.multinomial(int(n_ev_arr[j]), probs)
                        h[j, 0, 1:-1] = counts
                        h[j, 1, 1:-1] = counts
                    stk[f"h_{o}_{sel}_{cut}"] = h
                return stk

            for k, v in mk_stack(n_off, False).items():
                save[f"off__{k}"] = v
            for k, v in mk_stack(n_mix, True).items():
                save[f"mix__{k}"] = v
            np.savez(npz_path, **save)

            res = run_closure(
                npz_path, outdir, cut=cut, sel=sel, obs=("dptrel", "ds"),
                sps_label="off", f_true_list=(0.2, 0.5, 0.7), split_seed=42,
            )
            for rec in res["records"]:
                rf = rec["rate_fit"]
                sf = rec["shape_fit"]
                self.assertLessEqual(rec["f0_B"], 1.0)
                self.assertLess(abs(rf["f_fit"] - rec["f_true"]), 0.05)
                self.assertLess(abs(sf["f_fit"] - rec["f_true"]), 0.05)
                if rf["pull_f"] is not None:
                    self.assertLess(abs(rf["pull_f"]), 3.5)

    @unittest.skipUnless(_HAS_HEPMC_FJ, "pyhepmc/fastjet nao disponiveis neste ambiente")
    def test_z_side_veto_modes_and_muon_jet_overlap(self):
        # 2 muons do Z + parton neutro (pid=21) 30 GeV em eta=3.0
        arr = np.array([
            [30.0, 0.0, 0.0, 30.0, 13],
            [-30.0, 0.0, 0.0, 30.0, -13],
            [30.0, 0.0, 30.0 * np.sinh(3.0), 30.0 * np.cosh(3.0), 21],
        ], dtype=float)
        self.assertFalse(z_side_clean_array(arr, drop=(0, 1), mode="all", pt_min=20.0, jet_r=0.4, eta_max=4.5))
        self.assertTrue(z_side_clean_array(arr, drop=(0, 1), mode="charged", pt_min=20.0, jet_r=0.5, eta_max=2.0))

        # Pion carregado de 25 GeV em eta=1.5 deve ser vetado em ambos
        arr_ch = np.array([
            [30.0, 0.0, 0.0, 30.0, 13],
            [-30.0, 0.0, 0.0, 30.0, -13],
            [25.0, 0.0, 25.0 * np.sinh(1.5), 25.0 * np.cosh(1.5), 211],
        ], dtype=float)
        self.assertFalse(z_side_clean_array(arr_ch, drop=(0, 1), mode="charged", pt_min=20.0, jet_r=0.5, eta_max=2.0))

        # Sobreposicao muon-jato
        parr = np.array([[25.0, 0.0, 0.0, 25.0, 211]], dtype=float)
        self.assertTrue(has_muon_jet_overlap(arr_ch, (0, 1), [parr], dr_cut=0.5, jet_r=0.5, pt_min=20.0, eta_max=2.0))
        self.assertFalse(has_muon_jet_overlap(arr_ch, (0, 1), [np.array([[0.0, 25.0, 0.0, 25.0, 211]])], dr_cut=0.5))


if __name__ == "__main__":
    unittest.main()
