"""Testes unitarios para o pacote piloto SPS (MPI-OFF) CMSSW 106X."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from analysis.common.io.onoff_common import Acc, config_arrays
from analysis.data_das.src.run_data_sps_fit_and_r152 import (
    PRL_PT_GRID,
    accumulate_prl_cumulative,
    apply_jes_closure_to_jets,
    build_sps_off_partials_from_events,
    compute_prl_fig3_and_r152,
    fit_model_a_2param,
    generate_data_sps_plots,
    lookup_jes_closure,
    merge_data_mix_with_sps_off,
    run_fit_fdps_suite,
)
from cmssw_simulation.Run2_2017_UL.MPI_Zjets_MC_UL2017.scripts.hepmc_prefilter_sps import (
    PrefilterStats,
    evaluate_event_for_sps_filter,
)
from cmssw_simulation.Run2_2017_UL.MPI_Zjets_MC_UL2017.scripts.prepare_sps_production import (
    aggregate_prefilter_metas,
    build_sps_production_plan,
    filter_metas_matching_miniaod,
    sort_hepmc_files,
)

_SIM_ROOT = _REPO_ROOT / "cmssw_simulation" / "Run2_2017_UL" / "MPI_Zjets_MC_UL2017"


def _make_muon_pair(pt1: float, pt2: float, dphi: float = math.pi) -> list[tuple]:
    """Constroi par mu- / mu+ com M_ll ~ 2*sqrt(pt1*pt2) no plano transverso."""
    px1, py1 = pt1, 0.0
    px2, py2 = pt2 * math.cos(dphi), pt2 * math.sin(dphi)
    return [
        (pt1, 13, 101, px1, py1, 0.0, math.hypot(px1, py1)),
        (pt2, -13, 102, px2, py2, 0.0, math.hypot(px2, py2)),
    ]


class TestSimSpsPilot(unittest.TestCase):
    def test_evaluate_event_filters_and_exact_denominators(self):
        stats = PrefilterStats()

        # 1) Evento fiducial cz10 (ptZ=4 GeV) com 2 jatos fiduciais (25, 21 GeV) e peso +2.5
        ev1 = evaluate_event_for_sps_filter(
            weight=2.5,
            muons=_make_muon_pair(47.0, 43.0),
            jets=[(25.0, 0.5), (21.0, -1.0)],
        )
        self.assertFalse(ev1["bad_weight"])
        self.assertTrue(ev1["pass_filter"])
        self.assertAlmostEqual(ev1["z_fid"]["pt_z"], 4.0, places=6)
        self.assertEqual(ev1["n_jets_fid20"], 2)
        stats.update(ev1)

        # 2) Evento fiducial cz10 (ptZ=4 GeV) com peso NLO negativo (-0.5) e 1 jato frouxo (15 GeV)
        #    -> passa no pre-filtro (>=1j > 13 GeV), conta em sum_w_gen_z_fid, mas nao em eq2j20
        ev2 = evaluate_event_for_sps_filter(
            weight=-0.5,
            muons=_make_muon_pair(47.0, 43.0),
            jets=[(15.0, 0.2)],
        )
        self.assertTrue(ev2["pass_filter"])
        self.assertEqual(ev2["n_jets_fid20"], 0)
        stats.update(ev2)

        # 3) Evento fiducial inclusive (ptZ=30 GeV) sem jatos -> nao passa pre-filtro (ptZ>=25, 0j)
        #    mas deve entrar no denominador fiducial 'incl'
        ev3 = evaluate_event_for_sps_filter(
            weight=1.0,
            muons=_make_muon_pair(60.0, 30.0),
            jets=[],
        )
        self.assertFalse(ev3["pass_filter"])
        self.assertTrue(ev3["fid_cuts"]["incl"])
        self.assertFalse(ev3["fid_cuts"]["cz20"])
        stats.update(ev3)

        # 4) Evento fora da faixa de peso (DECISION-007: |w| >= 1e7) -> rejeitado
        ev4 = evaluate_event_for_sps_filter(
            weight=1.5e7,
            muons=_make_muon_pair(47.0, 43.0),
            jets=[(30.0, 0.0)],
        )
        self.assertTrue(ev4["bad_weight"])
        self.assertFalse(ev4["pass_filter"])
        stats.update(ev4)

        summary = stats.to_dict()
        self.assertEqual(summary["n_read"], 4)
        self.assertEqual(summary["n_bad_weight"], 1)
        self.assertEqual(summary["n_valid"], 3)
        self.assertEqual(summary["n_neg_weight"], 1)
        self.assertEqual(summary["n_passed"], 2)
        self.assertAlmostEqual(summary["sum_w_all"], 3.0, places=6)
        self.assertAlmostEqual(summary["sum_w_passed"], 2.0, places=6)

        fid_incl = summary["fid_by_cut"]["incl"]
        fid_cz10 = summary["fid_by_cut"]["cz10"]
        fid_cz2 = summary["fid_by_cut"]["cz2"]
        self.assertAlmostEqual(fid_incl["sum_w_gen_z_fid"], 3.0, places=6)
        self.assertAlmostEqual(fid_cz10["sum_w_gen_z_fid"], 2.0, places=6)
        self.assertAlmostEqual(fid_cz10["sum_w_gen_z_fid_eq2j20"], 2.5, places=6)
        self.assertAlmostEqual(fid_cz2["sum_w_gen_z_fid"], 0.0, places=6)

    def test_step0_gen_sps_cfg_structure(self):
        cfg_path = _SIM_ROOT / "configs" / "step0_GEN_sps_cfg.py"
        self.assertTrue(cfg_path.exists())
        txt = cfg_path.read_text(encoding="utf-8")
        for needle in (
            "HepMC2GenInfo",
            "process.generator",
            "lumi_id",
            "options.maxEvents",
            "seedMetaOut",
            "process.p = cms.Path(process.generator * process.generatorSmeared * process.genParticles)",
        ):
            self.assertIn(needle, txt)
        # CMSSW_10_6_48_patch1 usa Python 2.7: evitar f-strings e open(..., encoding=)
        self.assertIn("VarParsing()", txt)
        self.assertIsNone(re.search(r'(?<!\w)f["\']', txt))
        self.assertNotIn("encoding=", txt)

    def test_no_hardcoded_user_paths_and_shell_balance(self):
        bad_pat = re.compile(r"/afs/cern\.ch/user/m/mgeralde|/eos/cms/store/group/phys_smp/ec/mgeralde")
        targets = [
            _SIM_ROOT / "scripts" / "hepmc_prefilter_sps.py",
            _SIM_ROOT / "scripts" / "prepare_sps_production.py",
            _SIM_ROOT / "plugins" / "HepMC2GenInfo" / "plugins" / "HepMC2GenInfo.cc",
            _SIM_ROOT / "plugins" / "HepMC2GenInfo" / "plugins" / "BuildFile.xml",
            _SIM_ROOT / "configs" / "step0_GEN_sps_cfg.py",
            _SIM_ROOT / "jobs" / "run_sim_sps.sh",
            _SIM_ROOT / "jobs" / "run_prefilter_sps.sh",
            _SIM_ROOT / "jobs" / "run_sps_das_calibration.sh",
            _SIM_ROOT / "jobs" / "submit_sps_fullsim.sub",
            _SIM_ROOT / "jobs" / "submit_sps_prefilter.sub",
        ]
        for path in targets:
            self.assertTrue(path.exists(), f"Arquivo ausente: {path}")
            content = path.read_text(encoding="utf-8")
            self.assertIsNone(bad_pat.search(content), f"Caminho pessoal hardcoded em {path}")

        for sh_name in ("run_sim_sps.sh", "run_prefilter_sps.sh", "run_sps_das_calibration.sh"):
            sh_txt = (_SIM_ROOT / "jobs" / sh_name).read_text(encoding="utf-8")
            self.assertTrue(sh_txt.startswith("#!/bin/bash\n"), f"{sh_name} sem shebang")
            lines = [ln.strip() for ln in sh_txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            n_if = sum(1 for ln in lines if re.match(r"^if\b", ln))
            n_fi = sum(1 for ln in lines if ln == "fi")
            self.assertEqual(n_if, n_fi, f"Desbalanceamento if ({n_if}) != fi ({n_fi}) em {sh_name}")

        for sub_name in ("submit_sps_fullsim.sub", "submit_sps_prefilter.sub"):
            sub_path = _SIM_ROOT / "jobs" / sub_name
            sub_txt = sub_path.read_text(encoding="utf-8")
            self.assertIn("include : ../../../../config/condor_paths.inc", sub_txt)
            m = re.search(r"transfer_input_files\s*=\s*(.+)", sub_txt)
            self.assertIsNotNone(m)
            for item in m.group(1).split(","):
                it = item.strip()
                if not it or "$(" in it:
                    continue
                self.assertTrue((sub_path.parent / it).exists(), f"transfer_input_files ausente em {sub_name}: {it}")

        cc_txt = (_SIM_ROOT / "plugins" / "HepMC2GenInfo" / "plugins" / "HepMC2GenInfo.cc").read_text(encoding="utf-8")
        for needle in ("GenRunInfoProduct", "beginRunProduce"):
            self.assertIn(needle, cc_txt)

        cal_txt = (_SIM_ROOT / "jobs" / "run_sps_das_calibration.sh").read_text(encoding="utf-8")
        for needle in ("noDuplicateCheck", "--match-miniaod-dir", "sps_prefilter_totals_matched.json"):
            self.assertIn(needle, cal_txt)

        fit_py = _REPO_ROOT / "analysis" / "data_das" / "src" / "run_data_sps_fit_and_r152.py"
        self.assertTrue(fit_py.exists())
        self.assertIsNone(bad_pat.search(fit_py.read_text(encoding="utf-8")))

    def test_prepare_sps_production_plan_and_aggregate(self):
        files = [f"/eos/sim/gen_mpioff_seed{200001 + i}_p{i}.hepmc.gz" for i in range(1100)]
        plan = build_sps_production_plan(
            hepmc_files=list(reversed(files)),
            out_eos_base="/eos/sim/sps_fullsim_ul17",
            n_files_2j=1000,
            files_per_chunk_2j=2,
            n_files_1j=60,
            files_per_chunk_1j=1,
            prefilter_chunks_per_batch=10,
        )
        m = plan["manifest"]
        self.assertEqual(m["n_chunks_2j"], 500)
        self.assertEqual(m["n_chunks_1j"], 60)
        self.assertEqual(m["n_chunks_total"], 560)
        self.assertEqual(m["n_prefilter_batches"], 56)

        self.assertEqual(plan["chunks_2j"][0]["job_id"], 0)
        self.assertEqual(plan["chunks_2j"][0]["njet_min"], 2)
        self.assertTrue(plan["chunks_2j"][0]["inputs"][0].endswith("_p0.hepmc.gz"))
        self.assertTrue(plan["chunks_2j"][-1]["inputs"][-1].endswith("_p999.hepmc.gz"))

        self.assertEqual(plan["chunks_1j"][0]["job_id"], 1000)
        self.assertEqual(plan["chunks_1j"][0]["njet_min"], 1)
        self.assertTrue(plan["chunks_1j"][0]["inputs"][0].endswith("_p1000.hepmc.gz"))
        self.assertTrue(plan["chunks_1j"][-1]["inputs"][0].endswith("_p1059.hepmc.gz"))

        in_2j = {p for ch in plan["chunks_2j"] for p in ch["inputs"]}
        in_1j = {p for ch in plan["chunks_1j"] for p in ch["inputs"]}
        self.assertTrue(in_2j.isdisjoint(in_1j))
        self.assertEqual(sort_hepmc_files(["a_p10.hepmc.gz", "a_p2.hepmc.gz"]), ["a_p2.hepmc.gz", "a_p10.hepmc.gz"])

        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.meta.json"
            p2 = Path(td) / "b.meta.json"
            s1 = {
                "stats": {
                    "n_read": 100, "n_bad_weight": 0, "n_valid": 100, "n_neg_weight": 5,
                    "sum_w_all": 200.0, "sum_w2_all": 500.0, "n_passed": 10, "sum_w_passed": 20.0, "sum_w2_passed": 50.0,
                    "fid_by_cut": {"cz10": {"n_gen_z_fid": 30, "sum_w_gen_z_fid": 60.0, "sum_w2_gen_z_fid": 120.0, "sum_w_gen_z_fid_ge1j20": 4.0, "sum_w_gen_z_fid_eq2j20": 1.0, "sum_w_gen_z_fid_ge2j20": 2.0}},
                }
            }
            s2 = {
                "stats": {
                    "n_read": 50, "n_bad_weight": 1, "n_valid": 49, "n_neg_weight": 2,
                    "sum_w_all": 100.0, "sum_w2_all": 250.0, "n_passed": 5, "sum_w_passed": 10.0, "sum_w2_passed": 25.0,
                    "fid_by_cut": {"cz10": {"n_gen_z_fid": 15, "sum_w_gen_z_fid": 30.0, "sum_w2_gen_z_fid": 60.0, "sum_w_gen_z_fid_ge1j20": 2.0, "sum_w_gen_z_fid_eq2j20": 1.5, "sum_w_gen_z_fid_ge2j20": 1.5}},
                }
            }
            p1.write_text(json.dumps(s1), encoding="utf-8")
            p2.write_text(json.dumps(s2), encoding="utf-8")
            tot = aggregate_prefilter_metas([p1, p2])
            self.assertEqual(tot["n_meta_files"], 2)
            self.assertEqual(tot["n_read"], 150)
            self.assertEqual(tot["n_passed"], 15)
            self.assertAlmostEqual(tot["sum_w_all"], 300.0)
            self.assertAlmostEqual(tot["fid_by_cut"]["cz10"]["sum_w_gen_z_fid"], 90.0)
            self.assertAlmostEqual(tot["fid_by_cut"]["cz10"]["sum_w_gen_z_fid_eq2j20"], 2.5)

            # Match 1-para-1 com MINIAODSIM (job202 faltando)
            metas = [Path(td) / f"filtered_sps_2j_job{j:04d}.meta.json" for j in (201, 202, 203)]
            miniaods = [Path(td) / f"MINIAODSIM_UL17_sps_job{j}.root" for j in (201, 203)]
            matched, ids = filter_metas_matching_miniaod(metas, miniaods)
            self.assertEqual(ids, [201, 203])
            self.assertEqual(len(matched), 2)

    def test_data_sps_fit_and_r152_synthetic_closure(self):
        rng = np.random.default_rng(2026)
        n_blocks = 8
        sigma_sel = 0.04  # mb
        sigma_eff_true = 20.0  # mb -> DPS rate per Z0j = 0.04 / 20.0 = 0.002
        eps_z = 0.75
        fid_gen_cz10 = 100000.0 / eps_z  # effective RECO Z in cz10 = 100000

        def _sample_obs(kind: str) -> dict[str, float]:
            if kind == "off":
                return {
                    "dptrel": float(np.clip(rng.normal(0.65, 0.16), 0.05, 0.95)),
                    "ds": float(np.clip(rng.normal(0.85, 0.45), 0.05, math.pi - 0.05)),
                    "dphijj": float(np.clip(rng.normal(1.10, 0.55), 0.05, math.pi - 0.05)),
                }
            return {
                "dptrel": float(np.clip(rng.normal(0.22, 0.11), 0.02, 0.95)),
                "ds": float(np.clip(rng.normal(2.25, 0.45), 0.05, math.pi - 0.05)),
                "dphijj": float(np.clip(rng.normal(2.70, 0.35), 0.05, math.pi - 0.05)),
            }

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            on_blocks, mix_blocks = [], []
            n_above_0 = np.zeros(12)
            for _ in range(n_blocks):
                a_on, a_mix = Acc(), Acc()
                # 10,000 Z0j + 1,000 Z1j per block (nz_cz10 = 11,045 -> f0 ~ 0.905)
                for _ in range(10000):
                    a_on.fill(1.0, 5.0, 0, None, n_above_0)
                for _ in range(1000):
                    a_on.fill(1.0, 5.0, 1, None, n_above_0)
                # SPS (25 eq2) + DPS (10000 * 0.04 / 20.0 = 20 eq2) -> total ~45 eq2
                for _ in range(int(rng.poisson(25))):
                    a_on.fill(1.0, 5.0, 2, _sample_obs("off"), n_above_0)
                for _ in range(int(rng.poisson(20))):
                    a_on.fill(1.0, 5.0, 2, _sample_obs("mix"), n_above_0)
                n_mix_ev = 200
                w_mix = sigma_sel * 10000.0 / n_mix_ev
                for _ in range(n_mix_ev):
                    a_mix.fill(w_mix, 5.0, 2, _sample_obs("mix"), n_above_0)
                on_blocks.append(a_on.d)
                mix_blocks.append(a_mix.d)

            data_mix_npz = tmp / "merged_data_3tier_mix.npz"
            payload = dict(config_arrays())
            for k in on_blocks[0]:
                payload[f"on__{k}"] = np.stack([b[k] for b in on_blocks], axis=0)
                payload[f"mix__{k}"] = np.stack([b[k] for b in mix_blocks], axis=0)
            for c in ("incl", "cz20", "cz10", "cz5", "cz2"):
                payload[f"mix__nz0_{c}"] = np.full((n_blocks, 1), 10000.0)
            np.savez_compressed(str(data_mix_npz), **payload)

            # Synthetic SPS pre-filtered events (200 eq2 events over effective Z = 100,000 -> rate = 0.0020)
            sps_events = []
            for _ in range(200):
                pt1 = 35.0
                dphi = float(np.clip(rng.normal(1.10, 0.55), 0.1, math.pi - 0.1))
                pt2 = float(np.clip(pt1 * rng.uniform(0.25, 0.55), 20.5, 34.0))
                sps_events.append({
                    "w": 1.0,
                    "muons": [
                        {"pt": 47.0, "eta": 0.0, "y": 0.0, "phi": 0.0, "m": 0.10566, "q": 1, "w": 1.0},
                        {"pt": 42.0, "eta": 0.0, "y": 0.0, "phi": math.pi, "m": 0.10566, "q": -1, "w": 1.0},
                    ],
                    "jets": [
                        {"pt": pt1, "eta": 0.6, "y": 0.6, "phi": 0.8, "m": 2.0, "w": 1.0},
                        {"pt": pt2, "eta": -0.8, "y": -0.8, "phi": 0.8 + dphi, "m": 2.0, "w": 1.0},
                    ],
                })
            pref_totals = {
                "fid_by_cut": {
                    c: {
                        "n_gen_z_fid": fid_gen_cz10,
                        "sum_w_gen_z_fid": fid_gen_cz10,
                        "sum_w2_gen_z_fid": fid_gen_cz10,
                    }
                    for c in ("incl", "cz20", "cz15", "cz10", "cz5", "cz2")
                }
            }
            eps_dict = {c: {"eps_z": eps_z, "eps_z_err": 0.001} for c in ("incl", "cz20", "cz15", "cz10", "cz5", "cz2")}
            sps_blocks, sps_sum = build_sps_off_partials_from_events(sps_events, pref_totals, eps_dict, n_blocks=n_blocks)
            self.assertEqual(sps_sum["n_ge2_rec"], 200)

            merged_sps = merge_data_mix_with_sps_off(data_mix_npz, sps_blocks, tmp / "merged_sps.npz")
            fit_summary = run_fit_fdps_suite(merged_sps, tmp / "out", cuts=("cz10",), sels=("eq2",))
            seff_est = fit_summary["cz10_eq2_ds"]["rate_fit"]["sigma_eff"]
            self.assertTrue(12.0 <= seff_est <= 32.0, f"sigma_eff={seff_est} fora da faixa esperada (~20 mb)")

            # Synthetic PRL Fig. 3 & r_15/2 closure: Data = SPS + flat DPS
            data_ev_prl = [
                {
                    "w": 1.0,
                    "muons": [
                        {"pt": 45.5, "eta": 0.0, "y": 0.0, "phi": 0.0, "m": 0.10566, "q": 1, "w": 1.0},
                        {"pt": 44.5, "eta": 0.0, "y": 0.0, "phi": math.pi, "m": 0.10566, "q": -1, "w": 1.0},
                    ],
                    "jets": [{"pt": 28.0, "eta": 0.1, "y": 0.1, "phi": 1.2, "m": 1.0, "w": 1.0}],
                }
                for _ in range(100)
            ]
            sps_ev_prl = [
                {
                    "w": 1.0,
                    "muons": [
                        {"pt": 45.5, "eta": 0.0, "y": 0.0, "phi": 0.0, "m": 0.10566, "q": 1, "w": 1.0},
                        {"pt": 44.5, "eta": 0.0, "y": 0.0, "phi": math.pi, "m": 0.10566, "q": -1, "w": 1.0},
                    ],
                    "jets": [{"pt": 28.0, "eta": 0.1, "y": 0.1, "phi": 1.2, "m": 1.0, "w": 1.0}],
                }
                for _ in range(40)
            ]
            pref_1j = {
                "fid_by_cut": {
                    c: {"n_gen_z_fid": 100.0 / eps_z, "sum_w_gen_z_fid": 100.0 / eps_z, "sum_w2_gen_z_fid": 100.0 / eps_z}
                    for c in ("incl", "cz20", "cz15", "cz10", "cz5", "cz2")
                }
            }
            d_cum = accumulate_prl_cumulative(data_ev_prl)
            s_cum = accumulate_prl_cumulative(sps_ev_prl)
            prl_res = compute_prl_fig3_and_r152(d_cum, s_cum, eps_dict, pref_1j)
            self.assertAlmostEqual(prl_res["r152_avg_20_45"], 1.0, places=5)
            # Simula entrada com None (ex.: shape_fit sem erro) antes de plotar
            fit_summary["cz5_eq2_all3"] = {"shape_fit": {"sigma_eff": None, "el": None, "eh": None}}
            plots = generate_data_sps_plots(merged_sps, fit_summary, prl_res, tmp / "out")
            self.assertGreaterEqual(len(plots), 6)
            for p in plots:
                self.assertTrue(p.exists() and p.stat().st_size > 1000)

    def test_jes_closure_lookup_and_scaling(self):
        closure = {
            "y_bins": [[0.0, 1.3], [1.3, 2.0]],
            "pt_bins": [[20.0, 30.0], [30.0, 200.0]],
            "bins": [
                {"y_lo": 0.0, "y_hi": 1.3, "pt_lo": 20.0, "pt_hi": 30.0, "med_mc": 1.01, "med_sps": 1.07, "c_jes": 0.94},
                {"y_lo": 0.0, "y_hi": 1.3, "pt_lo": 30.0, "pt_hi": 200.0, "med_mc": 1.00, "med_sps": 1.05, "c_jes": 0.95},
                {"y_lo": 1.3, "y_hi": 2.0, "pt_lo": 20.0, "pt_hi": 30.0, "med_mc": 0.98, "med_sps": 1.04, "c_jes": 0.93},
                {"y_lo": 1.3, "y_hi": 2.0, "pt_lo": 30.0, "pt_hi": 200.0, "med_mc": 0.99, "med_sps": 1.05, "c_jes": 0.92},
            ],
        }
        self.assertAlmostEqual(lookup_jes_closure(25.0, 0.5, None), 1.0)
        self.assertAlmostEqual(lookup_jes_closure(25.0, 0.5, closure), 0.94)
        self.assertAlmostEqual(lookup_jes_closure(10.0, 0.5, closure), 0.94)
        self.assertAlmostEqual(lookup_jes_closure(500.0, 1.8, closure), 0.92)

        jets = [{"pt": 25.0, "eta": 0.4, "y": 0.4, "phi": 1.0, "m": 3.0, "w": 1.0}]
        scaled = apply_jes_closure_to_jets(jets, closure)
        self.assertAlmostEqual(scaled[0]["pt"], 25.0 * 0.94)
        self.assertAlmostEqual(scaled[0]["m"], 3.0 * 0.94)
        self.assertAlmostEqual(scaled[0]["eta"], 0.4)
        self.assertAlmostEqual(scaled[0]["y"], 0.4)
        self.assertAlmostEqual(scaled[0]["phi"], 1.0)
        self.assertAlmostEqual(scaled[0]["w"], 1.0)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            n_blocks = 4
            on_b, off_b, mix_b = [], [], []
            n_above_0 = np.zeros(12)
            for _ in range(n_blocks):
                a_on, a_off, a_mix = Acc(), Acc(), Acc()
                a_on.fill(100.0, 5.0, 0, None, n_above_0)
                a_off.fill(100.0, 5.0, 0, None, n_above_0)
                a_on.fill(1.0, 5.0, 2, {"dptrel": 0.3, "ds": 2.0, "dphijj": 2.5}, n_above_0)
                a_off.fill(1.0, 5.0, 2, {"dptrel": 0.6, "ds": 1.0, "dphijj": 1.2}, n_above_0)
                a_mix.fill(1.0, 5.0, 2, {"dptrel": 0.2, "ds": 2.5, "dphijj": 2.8}, n_above_0)
                on_b.append(a_on.d)
                off_b.append(a_off.d)
                mix_b.append(a_mix.d)
            payload = dict(config_arrays())
            for k in on_b[0]:
                payload[f"on__{k}"] = np.stack([b[k] for b in on_b], axis=0)
                payload[f"off__{k}"] = np.stack([b[k] for b in off_b], axis=0)
                payload[f"mix__{k}"] = np.stack([b[k] for b in mix_b], axis=0)
            for c in ("incl", "cz20", "cz10", "cz5", "cz2"):
                payload[f"mix__nz0_{c}"] = np.full((n_blocks, 1), 100.0)
            npz_p = tmp / "m.npz"
            np.savez_compressed(str(npz_p), **payload)
            prl_dummy = {
                "pt_grid": [20.0, 25.0],
                "per_cut": {
                    "cz2": {"y_data": [0.04, 0.02], "e_data": [0.005, 0.003], "y_sps": [0.01, 0.005], "y_pure": [0.03, 0.015], "e_pure": [0.005, 0.003]},
                    "cz15": {"y_data": [0.08, 0.04], "e_data": [0.005, 0.003], "y_sps": [0.04, 0.025], "y_pure": [0.04, 0.015], "e_pure": [0.005, 0.003]},
                },
                "r152": [0.75, 1.0],
                "er152": [0.15, 0.2],
                "r152_avg_20_45": 0.9,
                "er152_avg_20_45": 0.12,
            }
            plots = generate_data_sps_plots(npz_p, {}, prl_dummy, tmp / "out", jes_closure=closure)
            jes_png = tmp / "out" / "plots" / "data_sps_jes_closure.png"
            self.assertIn(jes_png, plots)
            self.assertTrue(jes_png.exists() and jes_png.stat().st_size > 1000)

    def test_model_a_2param_synthetic_closure(self):
        rng = np.random.default_rng(777)
        n_blocks = 8
        sigma_sel = 0.075
        sigma_eff_true = 15.0
        a_true = 0.80
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            on_b, off_b, mix_b = [], [], []
            n_above_0 = np.zeros(12)
            for _ in range(n_blocks):
                a_on, a_off, a_mix = Acc(), Acc(), Acc()
                for _ in range(10000):
                    a_on.fill(1.0, 5.0, 0, None, n_above_0)
                    a_off.fill(1.0, 5.0, 0, None, n_above_0)
                for _ in range(int(rng.poisson(50))):
                    a_off.fill(1.0, 5.0, 2, {"dptrel": float(np.clip(rng.normal(0.7, 0.15), 0.05, 0.95)),
                                                "ds": float(np.clip(rng.normal(0.8, 0.4), 0.05, 3.0)),
                                                "dphijj": float(np.clip(rng.normal(1.0, 0.5), 0.05, 3.0))}, n_above_0)
                for _ in range(int(rng.poisson(int(50 * a_true)))):
                    a_on.fill(1.0, 5.0, 2, {"dptrel": float(np.clip(rng.normal(0.7, 0.15), 0.05, 0.95)),
                                               "ds": float(np.clip(rng.normal(0.8, 0.4), 0.05, 3.0)),
                                               "dphijj": float(np.clip(rng.normal(1.0, 0.5), 0.05, 3.0))}, n_above_0)
                n_dps_on = int(rng.poisson(10000 * sigma_sel / sigma_eff_true))
                for _ in range(n_dps_on):
                    a_on.fill(1.0, 5.0, 2, {"dptrel": float(np.clip(rng.normal(0.22, 0.1), 0.02, 0.95)),
                                               "ds": float(np.clip(rng.normal(2.3, 0.4), 0.05, 3.0)),
                                               "dphijj": float(np.clip(rng.normal(2.7, 0.35), 0.05, 3.0))}, n_above_0)
                n_mix_ev = 400
                w_mix = sigma_sel * 10000.0 / n_mix_ev
                for _ in range(n_mix_ev):
                    a_mix.fill(w_mix, 5.0, 2, {"dptrel": float(np.clip(rng.normal(0.22, 0.1), 0.02, 0.95)),
                                                "ds": float(np.clip(rng.normal(2.3, 0.4), 0.05, 3.0)),
                                                "dphijj": float(np.clip(rng.normal(2.7, 0.35), 0.05, 3.0))}, n_above_0)
                on_b.append(a_on.d)
                off_b.append(a_off.d)
                mix_b.append(a_mix.d)
            payload = dict(config_arrays())
            for k in on_b[0]:
                payload[f"on__{k}"] = np.stack([b[k] for b in on_b], axis=0)
                payload[f"off__{k}"] = np.stack([b[k] for b in off_b], axis=0)
                payload[f"mix__{k}"] = np.stack([b[k] for b in mix_b], axis=0)
            for c in ("incl", "cz20", "cz10", "cz5", "cz2"):
                payload[f"mix__nz0_{c}"] = np.full((n_blocks, 1), 10000.0)
            npz_p = tmp / "model_a.npz"
            np.savez_compressed(str(npz_p), **payload)
            ma = fit_model_a_2param(npz_p, cuts=("cz10",), sels=("eq2",), obs_list=("ds",))
            res = ma["cz10_eq2_ds"]
            self.assertTrue(0.55 <= res["A"] <= 1.05, f"A={res['A']} fora da faixa esperada")
            self.assertTrue(10.0 <= res["sigma_eff"] <= 22.0, f"seff={res['sigma_eff']} fora da faixa esperada")
            self.assertTrue(math.isfinite(res["sigma_eff_err"]) and res["sigma_eff_err"] > 0.0)


if __name__ == "__main__":
    unittest.main()
