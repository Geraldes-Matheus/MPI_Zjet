"""Testes unitarios para os graficos da Campanha 009 (3 familias)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_UNIT_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_ROOT), str(_UNIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from analysis.dps_template_fit.src.plot_campaign009_results import (
    plot_injection_results,
    plot_obs_cats_on_off,
    plot_obs_fthr_variation,
    plot_rate_b_stacked_fit,
)
from analysis.dps_template_fit.src.wave1_models_and_injections import run_wave1_models_and_injections
from test_wave1_validation_suite import _make_synthetic_truth_dir, _make_synthetic_wave1_npz


class TestPlotCampaign009Results(unittest.TestCase):
    def test_family1_obs_cats_on_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_p = os.path.join(tmp, "m.npz")
            out1 = os.path.join(tmp, "f1")
            _make_synthetic_wave1_npz(npz_p, n_on=12, n_mix=12, n_truth=12)
            paths = plot_obs_cats_on_off(npz_p, out1, cuts=("cz2", "cz10", "incl"), sel="eq2")
            # 3 obs * (3 cuts + 1 panel) * 2 ext + njets * (3 cuts + 1 panel) * 2 ext = 32 arquivos
            self.assertEqual(len(paths), 32)
            for p in paths:
                self.assertTrue(os.path.exists(p), f"Falta {p}")
                self.assertGreater(os.path.getsize(p), 1000)

    def test_family2_obs_fthr_variation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = os.path.join(tmp, "truth")
            out2 = os.path.join(tmp, "f2")
            _make_synthetic_truth_dir(tdir, n_jobs=8)
            paths = plot_obs_fthr_variation(
                tdir, out2, branch="default", cuts=("cz2", "cz10", "incl"),
                sel="eq2", fthrs=(0.2, 0.5, 0.7, 0.9),
            )
            # 1 summary + 4 obs * 3 cuts * 2 views = 25 figuras * 2 ext = 50 arquivos
            self.assertEqual(len(paths), 50)
            self.assertTrue(os.path.exists(os.path.join(out2, "fthr_fractions_summary_eq2.png")))
            self.assertTrue(os.path.exists(os.path.join(out2, "fthr_by_cat_dphijj_eq2_cz2.pdf")))
            self.assertTrue(os.path.exists(os.path.join(out2, "fthr_by_thr_dptrel_eq2_incl.png")))

    def test_family3_injection_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_p = os.path.join(tmp, "m.npz")
            inj_dir = os.path.join(tmp, "inj")
            out3 = os.path.join(tmp, "f3")
            _make_synthetic_wave1_npz(npz_p, n_on=20, n_mix=20, n_truth=20)
            run_wave1_models_and_injections(
                npz_p, inj_dir, cuts=("cz2", "cz20"), sels=("eq2",),
                n_splits=2, n_splits_b3=2, n_toys=12, seed=42, make_plots=False,
            )
            run_wave1_models_and_injections(
                npz_p, inj_dir, cuts=("cz2", "cz20"), sels=("eq2",),
                only_rest_2d=True, n_rest_draws=8, seed=43, make_plots=False,
            )
            paths = plot_injection_results(
                os.path.join(inj_dir, "models_and_injections_results.json"),
                os.path.join(inj_dir, "rest_2d_bias_scan.json"),
                out3, npz_path=npz_p, cuts=("cz2", "cz20"), sel="eq2",
            )
            for stem in (
                "inj_01_model_comparison_plateau.png",
                "inj_02_block3_seff_scan.png",
                "inj_03a_proxy_r1_rest.png",
                "inj_03b_proxy_r3_beta.png",
                "inj_04_block3_plausible_summary.png",
                "inj_05_rest_2d_random_draws_proxy_R1_synth_tps.png",
                "inj_06_rest_2d_slopes_summary.png",
                "inj_07_stat_closure_toys.png",
            ):
                p = os.path.join(out3, stem)
                self.assertTrue(os.path.exists(p), f"Falta {p}")
                self.assertGreater(os.path.getsize(p), 1000)
            self.assertGreaterEqual(len(paths), 16)

    def test_family4_rate_b_stacked_fit(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            npz_p = os.path.join(tmp, "m.npz")
            out4 = os.path.join(tmp, "f4")
            _make_synthetic_wave1_npz(npz_p, n_on=20, n_mix=20, n_truth=20)
            paths = plot_rate_b_stacked_fit(npz_p, out4, cuts=("cz2", "cz20"), sel="eq2", obs="dptrel")
            self.assertEqual(len(paths), 16)  # (2 mix + 1 mix panel + 2 cdps + 1 cdps panel + 1 compare + 1 shape) * 2 ext
            for fn in (
                "rateB_fit_mix_dptrel_eq2_cz2.png",
                "rateB_fit_mix_dptrel_eq2_cz20.pdf",
                "rateB_fit_mix_dptrel_eq2_panel_2cuts.png",
                "rateB_fit_cdps_truth_dptrel_eq2_cz2.png",
                "rateB_fit_cdps_truth_dptrel_eq2_panel_2cuts.pdf",
                "rateB_compare_mix_vs_cdps_truth_dptrel_eq2.png",
                "rateB_signal_shape_mix_vs_cdps_dptrel_eq2.png",
                "rateB_fit_summary.json",
            ):
                p = os.path.join(out4, fn)
                self.assertTrue(os.path.exists(p), f"Falta {p}")
                self.assertGreater(os.path.getsize(p), 500)
            with open(os.path.join(out4, "rateB_fit_summary.json"), encoding="utf-8") as fh:
                s = json.load(fh)
            self.assertIn("event_mixing", s)
            self.assertIn("cdps_truth_shape", s)
            self.assertIn("cz2", s["event_mixing"])
            self.assertIn("cz2", s["cdps_truth_shape"])


if __name__ == "__main__":
    unittest.main()
