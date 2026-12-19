"""Testes unitários das correções físicas e estatísticas da Etapa 3."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from analysis.dps_template_fit.src.fit_fdps import rate_fit, rate_fit_joint
from analysis.prl_observables.src.prl_stats_utils import (
    compute_cumulative_stats,
    compute_profile_stats,
    compute_r152_with_cov,
)


class TestEtapa3Statistics(unittest.TestCase):
    def test_rate_fit_joint_reduces_to_fixed_f0_when_var_f0_zero(self):
        ron_v = np.array([0.12, 0.14, 0.16, 0.18])
        rsp_v = np.array([0.02, 0.04, 0.06, 0.08])
        T_v = np.array([2.5, 2.5, 2.5, 2.5])
        f0 = 0.8
        CRon = np.diag([1e-5, 1e-5, 1e-5, 1e-5])
        CRsp = np.diag([1e-5, 1e-5, 1e-5, 1e-5])
        CT = np.diag([1e-4, 1e-4, 1e-4, 1e-4])

        Cz_zero = np.zeros((5, 5))
        Cz_zero[:4, :4] = CRon

        res_fixed = rate_fit(ron_v - rsp_v, CRon + CRsp, f0 * T_v, (f0**2) * CT)
        res_joint_zero = rate_fit_joint(ron_v, rsp_v, T_v, f0, Cz_zero, CRsp, CT)

        self.assertAlmostEqual(res_fixed["g"], res_joint_zero["g"], places=6)
        self.assertAlmostEqual(res_fixed["el"], res_joint_zero["el"], places=6)
        self.assertAlmostEqual(res_fixed["eh"], res_joint_zero["eh"], places=6)

        # Com variancia nao nula de f0, a incerteza total sobre g deve aumentar
        Cz_f0 = Cz_zero.copy()
        Cz_f0[4, 4] = 0.02**2
        res_joint_f0 = rate_fit_joint(ron_v, rsp_v, T_v, f0, Cz_f0, CRsp, CT)
        self.assertGreater(res_joint_f0["eh"], res_fixed["eh"])

    def test_prl_profile_neff_and_r152_zero_guard(self):
        # 2 bins em pTZ: bin 0 com pesos não uniformes (N_eff < sumw)
        merged = {
            "bins_ptz": np.array([0.0, 1.0, 2.0]),
            "fig2_sumw": np.array([10.0, 5.0]),
            "fig2_sumw2": np.array([5.0, 1.0]),  # N_eff = 100/5 = 20 vs sumw = 10
            "fig2_sumwpT": np.array([100.0, 50.0]),
            "fig2_sumwpT2": np.array([1040.0, 520.0]),
        }
        _c, means, errs = compute_profile_stats(merged)
        self.assertAlmostEqual(means[0], 10.0)
        # var = 1040/10 - 100 = 4; err = sqrt(4 / 20)
        self.assertAlmostEqual(errs[0], math.sqrt(4.0 / 20.0), places=6)

        # Proteção contra pure_15 == 0
        p2 = np.array([0.1, 0.2])
        e2 = np.array([0.01, 0.02])
        p15 = np.array([0.0, 0.22])
        e15 = np.array([0.01, 0.02])
        r, er = compute_r152_with_cov({}, {}, p2, e2, p15, e15)
        self.assertTrue(np.isnan(r[0]))
        self.assertTrue(np.isnan(er[0]))
        self.assertAlmostEqual(r[1], 1.1)

    def test_prl_cumulative_event_level_preferred(self):
        bins_ptj = np.arange(0, 61, 1, dtype=float)
        sumw = np.zeros(60)
        sumw2 = np.zeros(60)
        cum_sumw = np.full(100, 4.0)
        cum_sumw2 = np.full(100, 9.0)
        _, y, e = compute_cumulative_stats(
            bins_ptj, sumw, sumw2, norm=2.0, cum_sumw=cum_sumw, cum_sumw2=cum_sumw2
        )
        self.assertAlmostEqual(y[0], 2.0)
        self.assertAlmostEqual(e[0], 1.5)


if __name__ == "__main__":
    unittest.main()
