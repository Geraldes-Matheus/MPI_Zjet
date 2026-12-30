"""Testes unitarios para o pacote piloto SPS (MPI-OFF) CMSSW 106X."""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cmssw_simulation.Run2_2017_UL.MPI_Zjets_MC_UL2017.scripts.hepmc_prefilter_sps import (
    PrefilterStats,
    evaluate_event_for_sps_filter,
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
            _SIM_ROOT / "plugins" / "HepMC2GenInfo" / "plugins" / "HepMC2GenInfo.cc",
            _SIM_ROOT / "plugins" / "HepMC2GenInfo" / "plugins" / "BuildFile.xml",
            _SIM_ROOT / "configs" / "step0_GEN_sps_cfg.py",
            _SIM_ROOT / "jobs" / "run_sim_sps.sh",
            _SIM_ROOT / "jobs" / "submit_sps_fullsim.sub",
        ]
        for path in targets:
            self.assertTrue(path.exists(), f"Arquivo ausente: {path}")
            content = path.read_text(encoding="utf-8")
            self.assertIsNone(bad_pat.search(content), f"Caminho pessoal hardcoded em {path}")

        sh_txt = (_SIM_ROOT / "jobs" / "run_sim_sps.sh").read_text(encoding="utf-8")
        self.assertTrue(sh_txt.startswith("#!/bin/bash\n"))
        for needle in ("--pu-file-list", "G4|GEANT4", "process.mix.input.fileNames", "MINIAODSIM_UL17_sps_job"):
            self.assertIn(needle, sh_txt)

        cc_txt = (_SIM_ROOT / "plugins" / "HepMC2GenInfo" / "plugins" / "HepMC2GenInfo.cc").read_text(encoding="utf-8")
        for needle in ("GenRunInfoProduct", "beginRunProduce"):
            self.assertIn(needle, cc_txt)
        lines = [ln.strip() for ln in sh_txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        n_if = sum(1 for ln in lines if re.match(r"^if\b", ln))
        n_fi = sum(1 for ln in lines if ln == "fi")
        self.assertEqual(n_if, n_fi, f"Desbalanceamento if ({n_if}) != fi ({n_fi}) em run_sim_sps.sh")

        sub_path = _SIM_ROOT / "jobs" / "submit_sps_fullsim.sub"
        sub_txt = sub_path.read_text(encoding="utf-8")
        self.assertIn("include : ../../../../config/condor_paths.inc", sub_txt)
        m = re.search(r"transfer_input_files\s*=\s*(.+)", sub_txt)
        self.assertIsNotNone(m)
        for item in m.group(1).split(","):
            it = item.strip()
            self.assertTrue((sub_path.parent / it).exists(), f"transfer_input_files ausente: {it}")


if __name__ == "__main__":
    unittest.main()
