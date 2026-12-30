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

from cmssw_simulation.Run2_2017_UL.MPI_Zjets_MC_UL2017.scripts.hepmc_prefilter_sps import (
    PrefilterStats,
    evaluate_event_for_sps_filter,
)
from cmssw_simulation.Run2_2017_UL.MPI_Zjets_MC_UL2017.scripts.prepare_sps_production import (
    aggregate_prefilter_metas,
    build_sps_production_plan,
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


if __name__ == "__main__":
    unittest.main()
