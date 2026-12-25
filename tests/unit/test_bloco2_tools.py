"""Testes unitarios do Bloco 2: sps_to_npz (SPS/sDPS/cDPS), closure fisico e audit_mix_covariance."""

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
from analysis.dps_template_fit.src.audit_mix_covariance import run_mix_cov_audit
from analysis.dps_template_fit.src.closure_test import run_closure
from mc_generation.pythia8.src.sps_to_npz import convert_truth_to_npz


class TestBloco2Tools(unittest.TestCase):
    def test_sps_to_npz_12col_separates_sps_sdps_cdps(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = os.path.join(tmp, "truth_sample")
            outdir = os.path.join(tmp, "npzs")
            tj = {
                "cuts": ["incl", "cz20", "cz10", "cz5", "cz2"],
                "nz_w": [100.0, 40.0, 20.0, 10.0, 5.0],
                "nz_w2": [100.0, 40.0, 20.0, 10.0, 5.0],
                "nz_n": [100, 40, 20, 10, 5],
                "n0_w": [80.0, 32.0, 16.0, 8.0, 4.0],
                "n0_w2": [80.0, 32.0, 16.0, 8.0, 4.0],
                "n1_w": [10.0, 4.0, 2.0, 1.0, 0.5],
                "n1_w2": [10.0, 4.0, 2.0, 1.0, 0.5],
            }
            with open(prefix + ".truth.json", "w", encoding="utf-8") as fh:
                json.dump(tj, fh)

            # 4 eventos >=2j (inclui peso negativo NLO):
            # w, ptz, nj, f1_dr, f2_dr, f1_gen, f2_gen, n_mpi_eta2, max_pt_mpi, dptrel, ds, dphijj
            rows = [
                [2.0,  1.2, 2, 0.1, 0.2, 0.1, 0.1, 0,  0.0, 0.2, 2.8, 2.9],  # cat0 (SPS)
                [1.5,  1.5, 2, 0.8, 0.2, 0.8, 0.2, 1, 22.0, 0.5, 1.9, 2.2],  # cat1 (sDPS)
                [3.0,  1.8, 2, 0.9, 0.8, 0.9, 0.8, 2, 25.0, 0.8, 1.1, 1.5],  # cat2 (cDPS)
                [-0.5, 8.0, 3, 0.2, 0.3, 0.1, 0.1, 0,  0.0, 0.3, 2.5, 2.6],  # cat0 (SPS neg weight)
            ]
            np.savetxt(prefix + ".cat.txt", np.array(rows))

            summ = convert_truth_to_npz(prefix, outdir, "t0", fthr=0.5, method="gen")
            self.assertEqual(summ["ncat"], [2, 1, 1])

            d_sps = np.load(os.path.join(outdir, "partial_onoffmix_sps_t0.npz"))
            d_sdps = np.load(os.path.join(outdir, "partial_onoffmix_sdps_t0.npz"))
            d_dps = np.load(os.path.join(outdir, "partial_onoffmix_dpstruth_t0.npz"))
            d_s01 = np.load(os.path.join(outdir, "partial_onoffmix_sps01_t0.npz"))

            # Conservacao exata em cz2: 2.0 (SPS) + 1.5 (sDPS) + 3.0 (cDPS)
            np.testing.assert_allclose(d_sps["h_dptrel_ge2_cz2"][0].sum(), 2.0)
            np.testing.assert_allclose(d_sdps["h_dptrel_ge2_cz2"][0].sum(), 1.5)
            np.testing.assert_allclose(d_dps["h_dptrel_ge2_cz2"][0].sum(), 3.0)
            np.testing.assert_allclose(
                d_s01["h_dptrel_ge2_incl"][0],
                d_sps["h_dptrel_ge2_incl"][0] + d_sdps["h_dptrel_ge2_incl"][0],
            )
            # Peso negativo em cz10
            np.testing.assert_allclose(d_sps["h_dptrel_ge2_cz10"][0].sum(), 2.0 - 0.5)

            # Metodo cms_veto (n_mpi_eta2 >= 2 e max_pt_mpi >= 20 -> apenas evento 3 vai para dpstruth)
            summ_cms = convert_truth_to_npz(prefix, outdir, "t_cms", method="cms_veto", cms_pt_cut=20.0)
            self.assertEqual(summ_cms["ncat"], [3, 0, 1])

    def _make_synthetic_merged(self, npz_path: str, n_off: int = 60, n_mix: int = 70, with_sdps: bool = False):
        rng = np.random.default_rng(2026)
        cut, sel = "cz2", "eq2"
        p_sps_dpt = np.array([0.25, 0.22, 0.18, 0.12, 0.08, 0.06, 0.04, 0.02, 0.02, 0.01])
        p_sdps_dpt = np.array([0.08, 0.10, 0.12, 0.14, 0.14, 0.12, 0.10, 0.08, 0.07, 0.05])
        p_mix_dpt = np.array([0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.18, 0.20])
        p_sps_ds = np.array([0.03, 0.04, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.16, 0.17])
        p_sdps_ds = np.array([0.07, 0.08, 0.09, 0.10, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11])
        p_mix_ds = np.full(NB, 1.0 / NB)

        save = {f"edge_{o}": EDGES[o] for o in ("dptrel", "ds", "dphijj")}
        save["thr_grid"] = THR

        def mk_stack(n_jobs, kind):
            stk = {}
            nz_val = 2000.0
            stk[f"nz_{cut}"] = np.tile([nz_val, nz_val, nz_val], (n_jobs, 1))
            if kind == "mix":
                stk[f"nz0_{cut}"] = np.tile([nz_val, nz_val, nz_val], (n_jobs, 1))
            nj = np.zeros((n_jobs, 2, NJMAX + 1))
            if kind in ("off", "on"):
                nj0 = rng.binomial(int(nz_val), 0.9, size=n_jobs).astype(float)
                nj[:, 0, 0] = nj0
                nj[:, 1, 0] = nj0
            mean_ev = {"off": 120, "sdps": 80, "mix": 300, "on": 240}[kind]
            nev_arr = rng.poisson(mean_ev, size=n_jobs)
            nj[:, 0, 2] = nev_arr
            nj[:, 1, 2] = nev_arr
            stk[f"nj_{cut}"] = nj
            pdpt = {"off": p_sps_dpt, "sdps": p_sdps_dpt, "mix": p_mix_dpt, "on": 0.4 * p_sps_dpt + 0.6 * p_mix_dpt}[kind]
            pds = {"off": p_sps_ds, "sdps": p_sdps_ds, "mix": p_mix_ds, "on": 0.4 * p_sps_ds + 0.6 * p_mix_ds}[kind]
            for o, probs in [("dptrel", pdpt), ("ds", pds), ("dphijj", np.full(NB, 1.0 / NB))]:
                h = np.zeros((n_jobs, 2, NB + 2))
                for j in range(n_jobs):
                    c = rng.multinomial(int(nev_arr[j]), probs)
                    h[j, 0, 1:-1] = c
                    h[j, 1, 1:-1] = c
                stk[f"h_{o}_{sel}_{cut}"] = h
            return stk

        for k, v in mk_stack(n_off, "on").items():
            save[f"on__{k}"] = v
        for k, v in mk_stack(n_off, "off").items():
            save[f"off__{k}"] = v
        for k, v in mk_stack(n_mix, "mix").items():
            save[f"mix__{k}"] = v
        if with_sdps:
            for k, v in mk_stack(n_off, "sdps").items():
                save[f"sdps__{k}"] = v
        save["mix__meta_fiducial_preset"] = np.array(["default"] * n_mix)
        np.savez(npz_path, **save)

    def test_physical_closure_with_sdps_component(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = os.path.join(tmp, "merged_sdps.npz")
            outdir = os.path.join(tmp, "closure_sdps")
            self._make_synthetic_merged(npz_path, n_off=60, n_mix=70, with_sdps=True)
            res = run_closure(
                npz_path, outdir, cut="cz2", sel="eq2", obs=("dptrel", "ds"),
                sps_label="off", f_true_list=(0.3, 0.5), f_sdps=0.25, split_seed=11,
            )
            self.assertEqual(len(res["records"]), 2)
            self.assertAlmostEqual(res["f_sdps"], 0.25)

    def test_audit_mix_covariance_stability(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = os.path.join(tmp, "merged_70mix.npz")
            outdir = os.path.join(tmp, "cov_audit")
            self._make_synthetic_merged(npz_path, n_off=60, n_mix=70, with_sdps=False)
            out = run_mix_cov_audit(
                npz_path, outdir, cut="cz2", sel="eq2", obs=("dptrel", "ds"),
                n_list=(20, 34, 50, 70), n_draws=3, seed=5,
            )
            rows = out["rows"]
            self.assertEqual([r["N_mix"] for r in rows], [20, 34, 50, 70])
            self.assertFalse(rows[0]["jackknife_active_rate"])
            self.assertTrue(rows[1]["jackknife_active_rate"])
            self.assertFalse(rows[1]["jackknife_active_shape"])
            self.assertTrue(rows[-1]["jackknife_active_shape"])
            self.assertEqual(rows[-1]["n_nonpos_T_max"], 0)
            self.assertEqual(rows[-1]["n_nonpos_S_max"], 0)
            self.assertLess(rows[-1]["kappa_S"]["mean"], rows[0]["kappa_S"]["mean"])


if __name__ == "__main__":
    unittest.main()
