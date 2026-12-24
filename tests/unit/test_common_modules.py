"""Testes unitários para config/paths.py e módulos puros de analysis/common/."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

import config.paths as cfg_paths
from analysis.common.io.hepmc import (
    get_max_abs_weight,
    partial_sjet_name,
    partial_stem,
    read_event_weight,
)
from analysis.common.io.metadata import (
    extract_meta,
    resolve_and_validate_grid,
    validate_metadata_match,
)
from analysis.common.io.onoff_common import Acc, EDGES, config_arrays, hist_index
from analysis.common.physics.observables import delta_phi_abs, delta_pt_rel, delta_s
from analysis.common.physics.selections import (
    PRD_2016_SELECTION,
    PRL_2024_SELECTION,
    filter_charged_tracks,
    select_z_dimuon,
)
from analysis.common.statistics.bootstrap import (
    bootstrap_r152,
    chi2_vs_value,
    gls_const,
    pure_mpi,
)
from analysis.common.statistics.uncertainties import (
    effective_sample_size,
    pocket_sigma_eff,
    propagate_covariance,
)


class _DummyNPZ:
    def __init__(self, mapping):
        self._d = mapping
        self.files = list(mapping.keys())

    def __getitem__(self, key):
        return self._d[key]


class TestConfigPaths(unittest.TestCase):
    def test_load_example_config(self):
        keys = (
            "PROJECT_BASE",
            "AFS_BASE",
            "EOS_BASE",
            "EOS_USER_BASE",
            "CMSSW_BASE",
            "LCG_SETUP",
            "PYTHIA8_DIR",
            "HEPMC_DIR",
            "PYTHON_LIBS",
            "OUTPUT_BASE",
        )
        saved = {k: os.environ.pop(k) for k in keys if k in os.environ}
        try:
            cfg = cfg_paths.load_config(env_file=_REPO_ROOT / "config" / "paths.example.env")
            for key in keys:
                self.assertIn(key, cfg)
            self.assertEqual(cfg["OUTPUT_BASE"], "/path/to/MPI_Zjet/output")
        finally:
            os.environ.update(saved)


class TestPhysicsSelectionsAndObservables(unittest.TestCase):
    def test_presets_distinct(self):
        self.assertEqual(PRD_2016_SELECTION.jet_radius, 0.5)
        self.assertEqual(PRL_2024_SELECTION.jet_radius, 0.4)
        self.assertTrue(PRL_2024_SELECTION.area_sub)
        self.assertFalse(PRD_2016_SELECTION.area_sub)

    def test_select_z_dimuon_and_tracks(self):
        # Dois muons opostos com massa ~91.2 GeV e pT_Z = 5 GeV
        particles = [
            (1, 13, 45.6, 0.0, 0.0, 45.6),
            (2, -13, -40.6, 0.0, 0.0, 40.6),
            (3, 211, 2.0, 1.0, 0.5, 2.3),
            (4, 22, 5.0, 0.0, 0.0, 5.0),  # neutro: deve ser ignorado
        ]
        z = select_z_dimuon(particles, pt_min=20.0, eta_max=2.5, mz_min=60.0, mz_max=120.0)
        self.assertIsNotNone(z)
        self.assertAlmostEqual(z["ptz"], 5.0, places=6)
        self.assertEqual(z["z_ids"], {1, 2})

        tracks = filter_charged_tracks(particles, exclude_ids=z["z_ids"], pt_min=0.5, eta_max=2.4)
        self.assertEqual(len(tracks), 1)
        self.assertAlmostEqual(tracks[0][0], 2.0)

    def test_observables_math(self):
        self.assertAlmostEqual(delta_phi_abs(0.1, 2 * math.pi - 0.1), 0.2, places=6)
        self.assertAlmostEqual(delta_pt_rel(10.0, 0.0, -10.0, 0.0), 0.0, places=6)
        self.assertAlmostEqual(delta_pt_rel(10.0, 0.0, 10.0, 0.0), 1.0, places=6)
        self.assertAlmostEqual(delta_s(10.0, 0.0, -5.0, 0.0), math.pi, places=6)
        self.assertIsNone(delta_s(0.0, 0.0, 10.0, 0.0))


class TestMetadataAndHepmcIO(unittest.TestCase):
    def test_partial_names(self):
        self.assertEqual(partial_stem("/tmp/sample_001.hepmc.gz"), "sample_001")
        self.assertEqual(partial_sjet_name("/tmp/sample_001.hepmc"), "partial_sjet_sample_001.npz")

    def test_resolve_grid_strict(self):
        missing = _DummyNPZ({"other": np.array([1.0])})
        with self.assertRaises(KeyError):
            resolve_and_validate_grid(missing)

        npz = _DummyNPZ({"bins_njets_above": np.array([15.0, 20.0, 30.0]), "meta_jet_r": np.array([0.4])})
        g = resolve_and_validate_grid(npz, cli_grid=None)
        np.testing.assert_allclose(g, [15.0, 20.0, 30.0])

        with self.assertRaises(ValueError):
            resolve_and_validate_grid(npz, cli_grid=[15.0, 25.0, 30.0])

        self.assertEqual(extract_meta(npz)["jet_r"], 0.4)
        with self.assertRaises(ValueError):
            validate_metadata_match({"jet_r": 0.4}, {"jet_r": 0.5}, ["jet_r"])

    def test_read_event_weight_guard(self):
        class _DummyEv:
            def __init__(self, weights):
                self.weights = weights

        self.assertEqual(read_event_weight(_DummyEv([])), (1.0, True))
        self.assertEqual(read_event_weight(_DummyEv([2374.2])), (2374.2, True))
        self.assertEqual(read_event_weight(_DummyEv([-52100.0])), (-52100.0, True))
        self.assertEqual(read_event_weight(_DummyEv([1.41e17])), (1.41e17, False))
        self.assertEqual(read_event_weight(_DummyEv([-1.0e12])), (-1.0e12, False))
        w_nan, ok_nan = read_event_weight(_DummyEv([float("nan")]))
        self.assertTrue(math.isnan(w_nan) and not ok_nan)
        self.assertEqual(read_event_weight(_DummyEv([float("inf")])), (float("inf"), False))

        old = os.environ.get("MAX_ABS_WEIGHT")
        try:
            os.environ["MAX_ABS_WEIGHT"] = "0"
            self.assertTrue(math.isinf(get_max_abs_weight()))
            self.assertEqual(read_event_weight(_DummyEv([1.41e17])), (1.41e17, True))
        finally:
            if old is None:
                os.environ.pop("MAX_ABS_WEIGHT", None)
            else:
                os.environ["MAX_ABS_WEIGHT"] = old

    def test_onoff_common_acc_and_boundaries(self):
        edges = EDGES["ds"]
        nb = len(edges) - 1
        self.assertEqual(hist_index(edges, -0.1), 0)
        self.assertEqual(hist_index(edges, math.pi), nb)
        self.assertEqual(hist_index(edges, math.pi + 0.1), nb + 1)

        acc = Acc()
        acc.fill(
            w=2.0,
            ptz=1.5,
            nj=2,
            obs={"dptrel": 0.25, "ds": math.pi, "dphijj": 3.0},
            n_above=np.ones(len(config_arrays()["thr_grid"])),
        )
        self.assertAlmostEqual(acc.d["nz_cz2"][0], 2.0)
        self.assertAlmostEqual(acc.d["nz_cz2"][1], 4.0)
        self.assertEqual(acc.d["nz_cz2"][2], 1.0)
        self.assertAlmostEqual(acc.d["h_ds_eq2_cz2"][0, nb], 2.0)
        self.assertAlmostEqual(acc.d["h_ds_ge2_cz2"][0, nb], 2.0)


class TestStatisticsAndUncertainties(unittest.TestCase):
    def test_neff_and_pocket_covariance(self):
        self.assertAlmostEqual(effective_sample_size(10.0, 2.5), 40.0)
        self.assertEqual(effective_sample_size(10.0, 0.0), 0.0)

        # sigma_eff = (R / f) * sigma_B = (500 / 0.8) * 0.05 = 31.25 mb
        val, err_diag = pocket_sigma_eff(0.05, 0.8, 500.0, errors=(0.001, 0.02, 5.0))
        self.assertAlmostEqual(val, 31.25, places=6)
        self.assertIsNotNone(err_diag)

        # Com covariancia positiva entre f e R (dg/df < 0, dg/dR > 0), variancia total cai
        cov_corr = np.array(
            [
                [0.001**2, 0.0, 0.0],
                [0.0, 0.02**2, 0.5 * 0.02 * 5.0],
                [0.0, 0.5 * 0.02 * 5.0, 5.0**2],
            ]
        )
        val2, err_corr = pocket_sigma_eff(0.05, 0.8, 500.0, cov=cov_corr)
        self.assertAlmostEqual(val2, 31.25, places=6)
        self.assertLess(err_corr, err_diag)

        with self.assertRaises(ValueError):
            propagate_covariance(np.array([1.0, 2.0]), np.eye(3))

    def test_bootstrap_and_gls(self):
        x = np.array([30.0, 30.0, 30.0])
        C = np.eye(3) * 4.0
        m, em, chi2, ndf = gls_const(x, C)
        self.assertAlmostEqual(m, 30.0)
        self.assertAlmostEqual(em, 2.0 / math.sqrt(3.0))
        self.assertAlmostEqual(chi2, 0.0)
        self.assertEqual(ndf, 2)

        c1, rank = chi2_vs_value(np.array([2.0, 2.0]), np.eye(2), value=1.0)
        self.assertAlmostEqual(c1, 2.0)
        self.assertEqual(rank, 2)

        on = {
            "S2": np.array([[2.0, 1.0], [3.0, 1.5], [2.5, 1.2]]),
            "N2": np.array([10.0, 12.0, 11.0]),
            "S15": np.array([[4.0, 2.0], [6.0, 3.0], [5.0, 2.4]]),
            "N15": np.array([20.0, 24.0, 22.0]),
        }
        off = {
            "S2": np.array([[1.0, 0.5], [1.0, 0.5], [1.0, 0.5]]),
            "N2": np.array([10.0, 10.0, 10.0]),
            "S15": np.array([[2.0, 1.0], [2.0, 1.0], [2.0, 1.0]]),
            "N15": np.array([20.0, 20.0, 20.0]),
        }
        n_p = pure_mpi(on["S2"], on["N2"], off["S2"], off["N2"])
        self.assertTrue(np.all(n_p > 0))
        r0, n2, n15, R, _, _ = bootstrap_r152(on, off, B=20, seed=42)
        self.assertEqual(R.shape, (20, 2))
        np.testing.assert_allclose(r0, n15 / n2)


if __name__ == "__main__":
    unittest.main()
