#!/usr/bin/env python3
"""Unit tests for `analysis/data_das` (Etapa 3A patcher, CRAB templates, and Etapa 3C converter/mixing)."""

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.data_das.patches.patch_das_core_dps import apply_all_patches
from analysis.data_das.src.das_to_onoff_npz import (
    PB_TO_MB,
    clean_and_select_jets,
    compute_dps_observables,
    fill_onoff_from_events,
    is_cms_veto_sps,
    plot_data_vs_mc_control,
    run_quantitative_data_mixing,
    select_dimuon,
)


from analysis.data_das.src.plot_dijet_trigger_control import (
    PT1_EDGES,
    accumulate_dijet_events,
    fit_power_law_plateau,
    plot_dijet_kinematics_control,
    plot_dps_vars_turnon_bias,
    plot_dps_vars_zb_vs_plateau,
    plot_pt1_spectrum_3tier,
    plot_pt1_spectrum_and_zerobias_need,
    plot_trigger_turnon_curves,
    stitch_zerobias_to_lowegjet,
)
from analysis.data_das.src.plot_prl_fig2_profile import (
    accumulate_fig2_events,
    compute_zb_mix_fig2_baseline,
    main as fig2_main,
    plot_prl_fig2_profile,
)
from analysis.data_das.src.plot_zjets_kinematic_control import (
    accumulate_zjets_events,
    compute_npv_weights,
    generate_all_kinematic_control_plots,
    project_hist,
)
from analysis.data_das.src.run_3tier_data_mixing import (
    build_3tier_donor_pool,
    main as run_3tier_main,
    plot_data_mix_mc_comparison,
    plot_prl_observables_data_mc,
    run_importance_sampled_mixing,
    stitch_zb_weight_from_donors,
)


class TestDataDas(unittest.TestCase):
    def test_crab_templates_valid_json_and_no_hardcoded_user_paths(self):
        cfg_dir = REPO_ROOT / "analysis" / "data_das" / "configs"
        bad_pat = re.compile(r"/afs/cern\.ch/user/m/mgeralde|/eos/cms/store/group/phys_smp/ec/mgeralde")
        for name in (
            "data_run2017h_lowpu.json.tmpl",
            "zerobias_run2017h_lowpu.json.tmpl",
            "mc_dyjets_minnlo_ul17_lowpu.json.tmpl",
        ):
            raw = (cfg_dir / name).read_text(encoding="utf-8")
            self.assertIsNone(bad_pat.search(raw), f"Hardcoded personal path in {name}")
            rendered = json.loads(raw.replace("${CRAB_OUT_LFN_BASE}", "/store/group/phys_smp/ec/test/das"))
            self.assertIn("datasets", rendered)
            self.assertIn("crab", rendered)

    def test_patch_das_core_dps_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = Path(tmp) / "Core"
            (core / "JetObservables" / "bin").mkdir(parents=True)
            (core / "Ntupliser" / "plugins").mkdir(parents=True)
            (core / "Ntupliser" / "python").mkdir(parents=True)

            (core / "JetObservables" / "bin" / "applyDPSskim.cc").write_text(
                'bool applyJetCut(const vector<RecJet>& recJets) {\n'
                '    for (const RecJet& recJet : recJets) {\n'
                '        if (recJet.AbsRap() > 2.0) continue;\n'
                '        if (recJet.CorrPt() < 20) return false;\n'
                '    }\n'
                '    return true;\n'
                '}\n'
                'bool applyZCut(const vector<RecMuon>& recMuons) {\n'
                '    if (recMuons.size() < 2) return false;\n'
                '    auto dimuon = recMuons[0] + recMuons[1];\n'
                '    return dimuon.CorrP4().M() >= 60 && dimuon.CorrP4().M() <= 120;\n'
                '}\n'
                'bool applyCleanJets(const vector<RecJet>& recJets, const vector<RecMuon>& recMuons) {\n'
                '    if (recMuons.size() < 2) return true; // No need to clean jets if there are no two muons\n'
                '    const auto& mu1 = recMuons[0];\n'
                '    const auto& mu2 = recMuons[1];\n\n'
                '    vector<RecJet> selectedRecJets;\n'
                '    for (const auto& jet : recJets) {\n'
                '        double dR_jet_mu1 = ROOT::Math::VectorUtil::DeltaR(jet.CorrP4(), mu1.CorrP4());\n'
                '        double dR_jet_mu2 = ROOT::Math::VectorUtil::DeltaR(jet.CorrP4(), mu2.CorrP4());\n\n'
                '        if (dR_jet_mu1 > 0.5 && dR_jet_mu2 > 0.5) {\n'
                '            selectedRecJets.push_back(jet);\n'
                '        }\n'
                '    }\n'
                '    return true;\n'
                '}\n'
                'void f() {\n'
                '    pt::ptree selectionNode = config.get_child("skim.DPS.selection");\n'
                '        if (scenario == "jetcut") {\n'
                '            selectionFuncs.push_back([&] { return applyJetCut(*recJets); });\n'
                '        }\n'
                '    .args("selection", "skims.DPS.selection", "Indicate selection scenario(s) (jetcut, Zcut, Muoncut, CleanJets)");\n'
                '}\n',
                encoding="utf-8",
            )
            (core / "JetObservables" / "bin" / "applyEventMixing.cc").write_text(
                'template<class Jet>\nbool overlappingJets (const vector<Jet>& jets)\n{\n'
                '    for (size_t i = 0; i < jets.size(); ++i) {\n'
                '        for (size_t j = i + 1; j < jets.size(); ++j) {\n'
                '            if (DeltaR(jets[i].p4, jets[j].p4) < 0.4)\n'
                '                return true;\n'
                '        }\n'
                '    }\n'
                '    return false;\n'
                '}\n'
                'void run() {\n'
                '    Long64_t nAttempted = 0;\n'
                '                if (reject)\n'
                '                    continue;\n'
                '            }\n\n'
                '            if (recMuons1 && recMuons2) {\n'
                '            }\n'
                '    cout << "Event-mixing efficiency = " << efficiency << "%." << endl;\n'
                '}\n',
                encoding="utf-8",
            )
            (core / "JetObservables" / "bin" / "applyPVshift.cc").write_text(
                'void run() {\n'
                '        const auto vertexZ = recPVs->front().location.z();\n'
                '        if (isMC) {\n'
                '            const auto genVertexZ = genPVs->front().location.z();\n'
                '        }\n'
                '}\n',
                encoding="utf-8",
            )
            (core / "JetObservables" / "bin" / "getDPSobservable.cc").write_text(
                '#include <cassert>\n'
                'struct PhysRevD_93_054019 {\n'
                '    string name;\n'
                '    double minjetpt;\n'
                '    unique_ptr<TH1F> h_delta_pt_rel;\n'
                '    unique_ptr<TH1F> h_delta_S;\n'
                '    unique_ptr<TH1F> h_jet_multiplicity;\n'
                '    PhysRevD_93_054019(string name_in, double minjetpt_in) :\n'
                '        name(name_in), minjetpt(minjetpt_in) {\n'
                '    }\n'
                '    void Fill() {\n'
                '            if (jet.CorrPt() > 20.0 && fabs(jet.AbsRap()) < 2.0)\n'
                '        // Fill DPS observables if there are at least two jets\n'
                '        if (selectedJets.size() >= 2) {\n'
                '                double delta_S = acos(dot_product_T / (dimuon.CorrPt() * dijet.CorrPt()));\n'
                '        }\n'
                '    }\n'
                '};\n'
                'struct ControlPlots {\n'
                '    ControlPlots() {\n'
                '        h_leadingjet_pt_vs_y = make_unique<TH2F>(\n'
                '            "leadingjet_pt_vs_y",\n'
                '            "Leading Jet p_{T} vs Rapidity;p_{T,jet1} [GeV];y_{jet1}",\n'
                '            50, 0, 200,   // x-axis: pT bins\n'
                '            50, -5, 5 // y-axis: rapidity\n'
                '        );\n\n    }\n'
                '    void Fill(const auto& dimuon, const vector<RecMuon>& muons, const vector<RecJet>& jets, double w) {\n'
                '        // Fill Z transverse momentum\n'
                '        h_ptZ->Fill(dimuon.CorrPt());\n\n'
                '        // Fill dimuon invariant mass\n'
                '        h_m_dimuon->Fill(dimuon.CorrP4().M());\n\n'
                '        // Fill muon pT\n'
                '        for (auto& mu : muons) {\n'
                '            h_pt_muons->Fill(mu.CorrPt());\n'
                '        }\n\n'
                '        // Fill jet observables\n'
                '        if (!jets.empty()) {\n'
                '            // Sort jets by descending pT for leading jet selection\n'
                '            vector<RecJet> sortedJets = jets;\n'
                '            std::sort(sortedJets.begin(), sortedJets.end(),\n'
                '                      [](const RecJet& a, const RecJet& b) { return a.CorrPt() > b.CorrPt(); });\n\n'
                '            // Inclusive jets\n'
                '            for (auto& jet : sortedJets) {\n'
                '                h_pt_jets->Fill(jet.CorrPt());\n\n'
                '                // ΔR(Z, jet)\n'
                '                double dR_Zj = ROOT::Math::VectorUtil::DeltaR(dimuon.CorrP4(), jet.CorrP4());\n'
                '                h_deltaR_Z_jets->Fill(dR_Zj);\n\n'
                '                // ΔR(muon, jet)\n'
                '                for (auto& mu : muons) {\n'
                '                    double dR_muj = ROOT::Math::VectorUtil::DeltaR(mu.CorrP4(), jet.CorrP4());\n'
                '                    h_deltaR_muon_jets->Fill(dR_muj);\n'
                '                }\n\n'
                '                // Fill inclusive jet pT vs rapidity\n'
                '                h_jet_pt_vs_y->Fill(jet.CorrPt(), jet.AbsRap());\n'
                '            }\n\n'
                '            // Leading jet only\n'
                '            const auto& leadingJet = sortedJets.front();\n'
                '            h_leadingjet_pt_vs_y->Fill(leadingJet.CorrPt(), leadingJet.AbsRap());\n'
                '        }\n'
                '    }\n'
                '};\n'
                'void getDPSobservable() {\n'
                '    PhysRevD_93_054019 prd_plots_inclusive("PhysRevD_inclusive", 20.0);\n'
                '    PhysRevD_93_054019 prd_plots_zpt_cut("PhysRevD_Zpt_LT_10", 20.0);\n'
                '            if (m_dimuon > 60.0 && m_dimuon < 120.0) {\n'
                '                prd_plots_inclusive.Fill(dimuon, *recJets, w_event);\n'
                '                if (dimuon.CorrPt() < 10.0) {\n'
                '                    prd_plots_zpt_cut.Fill(dimuon, *recJets, w_event);\n'
                '                }\n'
                '            }\n'
                '    prd_plots_inclusive.Write(fOut);\n'
                '    prd_plots_zpt_cut.Write(fOut);\n'
                '}\n',
                encoding="utf-8",
            )
            (core / "Ntupliser" / "plugins" / "Parameters.cc").write_text(
                "        lheEventToken = iCc<LHEEventProduct,InEvent>(lheLabel);\n",
                encoding="utf-8",
            )
            (core / "Ntupliser" / "plugins" / "Ntupliser.cc").write_text(
                "        iEvent.getByToken(p.lheEventToken, lheEvent);\n",
                encoding="utf-8",
            )
            (core / "Ntupliser" / "python" / "Ntupliser_cfg.py").write_text(
                '            "keep status >= 20 && status < 30",\n',
                encoding="utf-8",
            )

            first = apply_all_patches(core, dry_run=False)
            self.assertTrue(all(len(v) > 0 for v in first.values()), first)

            second = apply_all_patches(core, dry_run=False)
            self.assertTrue(all(len(v) == 0 for v in second.values()), f"Not idempotent: {second}")

    def test_physics_selection_and_cms_veto(self):
        mus = [
            {"pt": 46.0, "eta": 0.1, "phi": 0.0, "m": 0.10566, "q": 1},
            {"pt": 45.0, "eta": -0.1, "phi": math.pi, "m": 0.10566, "q": -1},
        ]
        z = select_dimuon(mus)
        self.assertIsNotNone(z)
        self.assertAlmostEqual(z["ptz"], 1.0, delta=0.2)

        jets = [
            {"pt": 40.0, "eta": 0.1, "phi": 0.05},  # overlaps mu1 (dR < 0.4)
            {"pt": 35.0, "eta": 1.0, "phi": 1.2, "w": 1.0},
            {"pt": 25.0, "eta": -0.8, "phi": 4.2, "w": 1.0},
            {"pt": 30.0, "eta": 0.5, "phi": 2.1, "w": 0.0},  # fails CMS Tight JetID
        ]
        _, sel = clean_and_select_jets(jets, z["mu1"], z["mu2"], dr_mu_jet=0.4)
        self.assertEqual(len(sel), 2)
        obs = compute_dps_observables(z, sel)
        self.assertTrue(0.0 <= obs["dptrel"] <= 1.0)
        self.assertTrue(0.0 <= obs["ds"] <= math.pi)
        self.assertTrue(0.0 <= obs["dphijj"] <= math.pi)

        self.assertTrue(is_cms_veto_sps([{"pt": 25.0, "eta": 2.5, "status": 33}]))
        self.assertFalse(is_cms_veto_sps([{"pt": 25.0, "eta": 1.0, "status": 33}]))

    def test_quantitative_mixing_merge_closure_and_control_plots(self):
        z0_events = []
        for i in range(60):
            phi_mu = (i % 6) * 0.5
            z0_events.append(
                {
                    "weight": 1.0,
                    "run": 306900 + (i % 3),
                    "npv": 1 if i % 2 == 0 else 2,
                    "muons": [
                        {"pt": 46.0, "eta": 0.0, "phi": phi_mu, "m": 0.10566, "q": 1},
                        {"pt": 44.0, "eta": 0.0, "phi": phi_mu + math.pi, "m": 0.10566, "q": -1},
                    ],
                    "jets": [],
                    "gen_particles": [{"pt": 10.0, "eta": 0.0, "status": 33}],
                }
            )

        dijet_events = []
        w_pb = 5000.0  # 5000 pb -> 5e-6 mb per event
        for j in range(120):
            dijet_events.append(
                {
                    "weight": w_pb,
                    "run": 306900 + (j % 3),
                    "jets": [
                        {"pt": 30.0, "eta": 0.8, "phi": 0.7},
                        {"pt": 28.0, "eta": -0.8, "phi": 2.3},
                    ],
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            part_dir = tpath / "partials"
            part_dir.mkdir()
            fill_onoff_from_events(
                z0_events,
                part_dir / "partial_onoffmix_on_0000.npz",
                label="on",
                cms_veto_pt=20.0,
                sps_out_path=part_dir / "partial_onoffmix_sps_0000.npz",
            )
            fill_onoff_from_events(
                z0_events,
                part_dir / "partial_onoffmix_off_0000.npz",
                label="off",
            )
            mix_stats = run_quantitative_data_mixing(
                z0_events,
                dijet_events,
                part_dir,
                k_reuse=10,
                n_blocks=5,
                dr_mu_jet=0.4,
                dr_jet_jet=0.4,
                seed=7,
            )
            self.assertEqual(mix_stats["n_blocks"], 5)
            self.assertGreater(mix_stats["accepted"], 0)

            merged = tpath / "merged.npz"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "analysis" / "dps_template_fit" / "src" / "ana_onoffmix_merge_v2.py"),
                    str(part_dir),
                    str(merged),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Salvo:", proc.stdout)

            with np.load(merged) as z:
                nz0 = float(np.sum(z["mix__nz0_incl"]))
                self.assertAlmostEqual(nz0, 60.0, places=6)
                t_meas = float(np.sum(z["mix__h_dptrel_eq2_incl"][:, 0, 1:-1])) / nz0
                sigma_sel_tot_mb = 120 * w_pb * PB_TO_MB
                p_acc = mix_stats["accepted"] / mix_stats["attempted"]
                self.assertAlmostEqual(t_meas, sigma_sel_tot_mb * p_acc, delta=sigma_sel_tot_mb * 0.05)

            # Verify invariance with match_run=False
            part_dir2 = tpath / "partials_nomatch"
            mix_stats2 = run_quantitative_data_mixing(
                z0_events,
                dijet_events,
                part_dir2,
                k_reuse=10,
                n_blocks=5,
                dr_mu_jet=0.4,
                dr_jet_jet=0.4,
                match_run=False,
                seed=11,
            )
            merged2 = tpath / "merged2.npz"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "analysis" / "dps_template_fit" / "src" / "ana_onoffmix_merge_v2.py"),
                    str(part_dir2),
                    str(merged2),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            with np.load(merged2) as z2:
                nz0_2 = float(np.sum(z2["mix__nz0_incl"]))
                t_meas2 = float(np.sum(z2["mix__h_dptrel_eq2_incl"][:, 0, 1:-1])) / nz0_2
                p_acc2 = mix_stats2["accepted"] / mix_stats2["attempted"]
                self.assertAlmostEqual(t_meas2, sigma_sel_tot_mb * p_acc2, delta=sigma_sel_tot_mb * 0.05)

            plots = plot_data_vs_mc_control(merged, tpath / "plots", cuts=("incl",))
            # Z+0j has no jets so on/off have 0 eq2 entries; verify no crash and clean return
            self.assertIsInstance(plots, list)

    def test_muon_weight_selection_sf_and_npv1_filter(self):
        # First muon fails TightID/TightRelIso (w=0.0) and must be ignored
        mus_with_fail = [
            {"pt": 60.0, "eta": 0.0, "phi": 1.0, "m": 0.10566, "q": 1, "w": 0.0},
            {"pt": 46.0, "eta": 0.1, "phi": 0.0, "m": 0.10566, "q": 1, "w": 0.98},
            {"pt": 45.0, "eta": -0.1, "phi": math.pi, "m": 0.10566, "q": -1, "w": 0.95},
        ]
        z = select_dimuon(mus_with_fail)
        self.assertIsNotNone(z)
        self.assertAlmostEqual(z["mu1"]["pt"], 46.0)
        self.assertAlmostEqual(z["mu2"]["pt"], 45.0)
        self.assertAlmostEqual(z["mu_sf"], 0.98 * 0.95, places=6)

        # Fewer than 2 passing muons -> None
        mus_one_pass = [
            {"pt": 60.0, "eta": 0.0, "phi": 1.0, "m": 0.10566, "q": 1, "w": 0.0},
            {"pt": 46.0, "eta": 0.1, "phi": 0.0, "m": 0.10566, "q": 1, "w": 1.0},
            {"pt": 45.0, "eta": -0.1, "phi": math.pi, "m": 0.10566, "q": -1, "w": 0.0},
        ]
        self.assertIsNone(select_dimuon(mus_one_pass))

        evs = [
            {"weight": 2.0, "npv": 1, "muons": mus_with_fail, "jets": []},
            {"weight": 2.0, "npv": 3, "muons": mus_with_fail, "jets": []},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            p_npv1 = tpath / "partial_npv1.npz"
            stats = fill_onoff_from_events(evs, p_npv1, label="mc", only_npv1=True)
            self.assertEqual(stats["n_z_kept"], 1)
            with np.load(p_npv1) as zf:
                self.assertAlmostEqual(float(zf["nz_incl"][0]), 2.0 * 0.98 * 0.95, places=6)

            z0_mix = [
                {"weight": 1.0, "run": 1, "npv": 1, "muons": mus_with_fail, "jets": []},
                {"weight": 1.0, "run": 1, "npv": 2, "muons": mus_with_fail, "jets": []},
            ] * 10
            dj_mix = [
                {
                    "weight": 1000.0,
                    "run": 1,
                    "npv": 1,
                    "jets": [{"pt": 30.0, "eta": 0.8, "phi": 0.7}, {"pt": 28.0, "eta": -0.8, "phi": 2.3}],
                },
                {
                    "weight": 1000.0,
                    "run": 1,
                    "npv": 2,
                    "jets": [{"pt": 30.0, "eta": 0.8, "phi": 0.7}, {"pt": 28.0, "eta": -0.8, "phi": 2.3}],
                },
            ] * 10
            mix_dir = tpath / "mix"
            mstats = run_quantitative_data_mixing(
                z0_mix, dj_mix, mix_dir, k_reuse=5, n_blocks=2, only_npv1=True, seed=3
            )
            self.assertEqual(mstats["n_z0"], 10)
            self.assertEqual(mstats["n_dijet"], 10)
            merged = tpath / "merged_npv1.npz"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "analysis" / "dps_template_fit" / "src" / "ana_onoffmix_merge_v2.py"),
                    str(mix_dir),
                    str(merged),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            with np.load(merged) as zm:
                expected_nz0 = 10.0 * 0.98 * 0.95
                self.assertAlmostEqual(float(np.sum(zm["mix__nz0_incl"])), expected_nz0, places=5)
                t_meas = float(np.sum(zm["mix__h_dptrel_eq2_incl"][:, 0, 1:-1])) / float(np.sum(zm["mix__nz0_incl"]))
                sigma_sel_mb = 10 * 1000.0 * PB_TO_MB
                p_acc = mstats["accepted"] / mstats["attempted"]
                self.assertAlmostEqual(t_meas, sigma_sel_mb * p_acc, delta=sigma_sel_mb * 0.05)

    def test_plot_dijet_trigger_control_synthetic(self):
        rng = np.random.default_rng(123)
        low_evs, high_evs = [], []
        # Generate synthetic power-law spectrum dsigma/dpT ~ pT^-5 with 10x efficiency drop < 43 GeV
        dpt_low = (132.0 - 21.0) / 299.0
        for pt1 in np.linspace(21.0, 132.0, 300):
            w = 1e9 * (pt1 ** -5.0) * dpt_low * (0.1 if pt1 < 43.0 else 1.0)
            phi1 = float(rng.uniform(-math.pi, math.pi))
            low_evs.append({
                "weight": w,
                "jets": [
                    {"pt": float(pt1), "eta": 0.4, "phi": phi1},
                    {"pt": float(max(20.5, pt1 * 0.85)), "eta": -0.4, "phi": phi1 + math.pi - 0.1},
                ],
            })
        dpt_high = (350.0 - 134.0) / 199.0
        for pt1 in np.linspace(134.0, 350.0, 200):
            w = 1e9 * (pt1 ** -5.0) * dpt_high
            phi1 = float(rng.uniform(-math.pi, math.pi))
            high_evs.append({
                "weight": w,
                "jets": [
                    {"pt": float(pt1), "eta": 0.3, "phi": phi1},
                    {"pt": float(pt1 * 0.85), "eta": -0.3, "phi": phi1 + math.pi - 0.05},
                ],
            })

        low_acc = accumulate_dijet_events(low_evs)
        high_acc = accumulate_dijet_events(high_evs)
        # Synthetic ZeroBias following pT^-5 over [20.5, 83.5] GeV with 1e-3 relative scale
        zb_evs = []
        dpt_zb = (83.5 - 20.5) / 119.0
        for pt1 in np.linspace(20.5, 83.5, 120):
            phi1 = float(rng.uniform(-math.pi, math.pi))
            zb_evs.append({
                "weight": 1e6 * (pt1 ** -5.0) * dpt_zb,
                "jets": [
                    {"pt": float(pt1), "eta": 0.4, "phi": phi1},
                    {"pt": float(max(20.5, pt1 * 0.85)), "eta": -0.4, "phi": phi1 + math.pi - 0.1},
                ],
            })
        zb_acc = accumulate_dijet_events(zb_evs)
        stitch = stitch_zerobias_to_lowegjet(zb_acc, low_acc, pt_min=43.0, pt_max=84.0)
        self.assertGreater(stitch["w_zb_pb"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            res = plot_pt1_spectrum_and_zerobias_need(low_acc, high_acc, tpath / "pt1.png")
            self.assertGreater(res["power_law"]["n"], 3.5)
            self.assertLess(res["obs_over_extrap_below43"], 0.25)
            res3 = plot_pt1_spectrum_3tier(stitch["scaled_zb_acc"], low_acc, high_acc, tpath / "pt1_3tier.png")
            self.assertGreater(res3["obs_over_extrap_below43"], 0.7)
            self.assertLess(res3["obs_over_extrap_below43"], 1.3)
            plot_dijet_kinematics_control(low_acc, high_acc, tpath / "kin.png")
            plot_dps_vars_turnon_bias(low_acc, high_acc, tpath / "bias.png")
            plot_dps_vars_zb_vs_plateau(stitch["scaled_zb_acc"], low_acc, high_acc, tpath / "zb_vs_plat.png")
            fake_curves = {
                "emulation/HLT15": {
                    "0.0-0.5": {
                        "x": np.array([20.0, 30.0, 43.0, 80.0]),
                        "y": np.array([0.05, 0.40, 0.99, 1.0]),
                        "yerr_lo": np.zeros(4),
                        "yerr_hi": np.zeros(4),
                    }
                }
            }
            plot_trigger_turnon_curves(fake_curves, {15: {"0.0-0.5": 43.0}}, tpath / "turnon.png")
            for fn in ("pt1.png", "pt1_3tier.png", "kin.png", "bias.png", "zb_vs_plat.png", "turnon.png"):
                self.assertTrue((tpath / fn).exists(), f"Missing {fn}")

    def test_plot_zjets_kinematic_control_synthetic(self):
        rng = np.random.default_rng(42)

        def _make_events(n_events: int, npv_probs: list[float], *, with_intpu: bool = False) -> list[dict]:
            evs = []
            npv_choices = np.array([1, 2, 3, 4, 5, 6], dtype=int)
            for idx in range(n_events):
                npv = int(rng.choice(npv_choices, p=npv_probs))
                phi_m1 = float(rng.uniform(-math.pi, math.pi))
                pt1_mu = float(rng.uniform(35.0, 55.0))
                pt2_mu = float(rng.uniform(30.0, 48.0))
                eta1 = float(rng.uniform(-0.8, 0.8))
                eta2 = float(rng.uniform(-0.8, 0.8))
                # Ensure some cz10 (pT^Z < 10 GeV) events and some higher pT^Z events
                dphi_mu = math.pi - (0.05 if idx % 2 == 0 else 0.6)
                mu1 = {"pt": pt1_mu, "eta": eta1, "y": eta1, "phi": phi_m1, "m": 0.10566, "q": 1, "w": 1.0}
                mu2 = {"pt": pt2_mu, "eta": eta2, "y": eta2, "phi": phi_m1 + dphi_mu, "m": 0.10566, "q": -1, "w": 0.98}
                jets = []
                if idx % 3 == 0:
                    pj1 = float(rng.uniform(-math.pi, math.pi))
                    jets = [
                        {"pt": float(rng.uniform(22.0, 45.0)), "eta": 0.5, "y": 0.5, "phi": pj1, "m": 4.0, "emf": 0.4},
                        {"pt": float(rng.uniform(21.0, 35.0)), "eta": -0.5, "y": -0.5, "phi": pj1 + math.pi - 0.15, "m": 4.0, "emf": 0.5},
                    ]
                evs.append({"weight": 1.0, "npv": npv, "intpu": 3.0 if with_intpu else None, "muons": [mu1, mu2], "jets": jets})
            return evs

        data_acc = accumulate_zjets_events(_make_events(180, [0.25, 0.30, 0.20, 0.12, 0.08, 0.05], with_intpu=False))
        mc_acc = accumulate_zjets_events(_make_events(400, [0.06, 0.10, 0.14, 0.20, 0.25, 0.25], with_intpu=True))
        yz_w, _ = project_hist(data_acc, "y_z", None)
        self.assertGreaterEqual(int(np.sum(yz_w > 0)), 2)
        phiz_w, _ = project_hist(data_acc, "phi_z", None)
        self.assertGreaterEqual(int(np.sum(phiz_w > 0)), 2)

        w_pu = compute_npv_weights(data_acc, mc_acc)
        d_w, _ = project_hist(data_acc, "npv", None)
        m_w, _ = project_hist(mc_acc, "npv", w_pu)
        self.assertGreater(float(np.sum(d_w)), 0.0)
        self.assertGreater(float(np.sum(m_w)), 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            summary = generate_all_kinematic_control_plots(data_acc, mc_acc, tpath, pu_reweight_npv=False)
            self.assertAlmostEqual(summary["mc_raw"]["mean_intpu"], 3.0, places=5)
            self.assertAlmostEqual(summary["data"]["mean_npv"], summary["mc_pu_rew"]["mean_npv"], places=5)
            self.assertTrue(math.isfinite(summary["data"]["r_eq2_cz10"]))
            summary_pu = generate_all_kinematic_control_plots(data_acc, mc_acc, tpath / "pu", pu_reweight_npv=True)
            self.assertTrue(math.isfinite(summary_pu["mc_pu_rew"]["mean_npv"]))
            for fn in (
                "zjets_control_z_and_pu.png",
                "zjets_control_muons.png",
                "zjets_control_jets_incl.png",
                "zjets_control_jets_cz10.png",
                "zjets_control_cz10_dps_purew.png",
                "zjets_kinematic_control_summary.json",
            ):
                self.assertTrue((tpath / fn).exists(), f"Missing {fn}")

    def test_run_3tier_data_mixing_closure_and_plots(self):
        rng = np.random.default_rng(77)
        z0_seeds = []
        raw_z_evs = []
        for idx in range(60):
            phi_m1 = float(rng.uniform(-math.pi, math.pi))
            dphi = math.pi - (0.05 if idx % 2 == 0 else 0.5)
            mu1 = {"pt": 46.0, "eta": 0.2, "y": 0.2, "phi": phi_m1, "m": 0.10566, "q": 1, "w": 1.0}
            mu2 = {"pt": 45.0, "eta": -0.2, "y": -0.2, "phi": phi_m1 + dphi, "m": 0.10566, "q": -1, "w": 0.98}
            z_info = select_dimuon([mu1, mu2])
            self.assertIsNotNone(z_info)
            z0_seeds.append({"z_info": z_info, "w": float(z_info["mu_sf"])})
            jets = []
            if idx % 4 == 0:
                pj = float(rng.uniform(-math.pi, math.pi))
                jets = [
                    {"pt": 30.0, "eta": 0.6, "y": 0.6, "phi": pj, "w": 1.0},
                    {"pt": 24.0, "eta": -0.6, "y": -0.6, "phi": pj + math.pi - 0.15, "w": 1.0},
                ]
            raw_z_evs.append({"weight": 1.0, "npv": 1, "muons": [mu1, mu2], "jets": jets})

        def _make_donor(pt1: float) -> dict:
            phi1 = float(rng.uniform(-math.pi, math.pi))
            return {
                "pt1": pt1,
                "jets": [
                    {"pt": pt1, "eta": 0.5, "y": 0.5, "phi": phi1},
                    {"pt": max(21.0, pt1 * 0.75), "eta": -0.5, "y": -0.5, "phi": phi1 + math.pi - 0.2},
                ],
            }

        zb_donors = [_make_donor(pt) for pt in np.linspace(21.0, 80.0, 40)]
        low_donors = [{**_make_donor(pt), "w_pb": 5000.0} for pt in np.linspace(44.0, 130.0, 40)]
        high_donors = [{**_make_donor(pt), "w_pb": 100.0} for pt in np.linspace(140.0, 250.0, 20)]

        stitch = stitch_zb_weight_from_donors(zb_donors, low_donors, pt_min=43.0, pt_max=84.0)
        self.assertGreater(stitch["w_zb_pb"], 0.0)
        pool_mb, tier_info = build_3tier_donor_pool(
            zb_donors, low_donors, high_donors, w_zb_pb=stitch["w_zb_pb"]
        )
        self.assertGreater(tier_info["sigma_tot_mb"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            partials = tpath / "partials"
            partials.mkdir()
            fill_onoff_from_events(raw_z_evs, partials / "partial_onoffmix_on_0000.npz", label="on")
            fill_onoff_from_events(raw_z_evs, partials / "partial_onoffmix_off_0000.npz", label="off")
            mstats = run_importance_sampled_mixing(z0_seeds, pool_mb, partials, k_reuse=10, n_blocks=4, seed=7)
            self.assertGreater(mstats["accepted"], 0)

            merged = tpath / "merged.npz"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "analysis" / "dps_template_fit" / "src" / "ana_onoffmix_merge_v2.py"),
                    str(partials),
                    str(merged),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            with np.load(merged) as zm:
                t_meas = float(np.sum(zm["mix__h_dptrel_eq2_incl"][:, 0, 1:-1])) / float(np.sum(zm["mix__nz0_incl"]))
                expected_t = tier_info["sigma_tot_mb"] * mstats["p_acc"]
                self.assertAlmostEqual(t_meas, expected_t, delta=expected_t * 0.05)

            plots = plot_data_mix_mc_comparison(merged, tpath / "plots", cuts=("incl", "cz10"))
            self.assertTrue(any(p.endswith("data_vs_dpsmix_dptrel_eq2_cz10.png") for p in plots))
            self.assertTrue(any(p.endswith("data_vs_dpsmix_dptrel_eq2_cz10_log_dnn.png") for p in plots))

            rc = run_3tier_main(["--replot-only", str(merged), "--out-dir", str(tpath / "replot"), "--sel", "both", "--prl-plots"])
            self.assertEqual(rc, 0)
            self.assertTrue((tpath / "replot" / "data_vs_dpsmix_dptrel_ge2_cz10_log_dnn.png").exists())
            prl_plots = plot_prl_observables_data_mc(merged, tpath / "prl")
            self.assertEqual(len(prl_plots), 6)
            for fn in (
                "prl_mean_njet_vs_ptmin.png",
                "prl_fig3_cz2_data_mc_mix.png",
                "prl_fig3_cz10_data_mc_mix.png",
                "prl_fig3_cz2_data_mc_mix_2to60.png",
                "prl_njet_multiplicity_cuts.png",
                "prl_ratio_to_cz2_vs_ptmin.png",
            ):
                self.assertTrue((tpath / "replot" / fn).exists(), f"Missing {fn}")
            self.assertFalse((tpath / "replot" / "prl_mix_transfer_vs_data_rate.png").exists())

    def test_plot_prl_fig2_profile_synthetic(self):
        rng = np.random.default_rng(101)
        evs = []
        for idx in range(100):
            phi1 = float(rng.uniform(-math.pi, math.pi))
            dphi = math.pi - (0.05 if idx % 3 == 0 else 0.45)
            mu1 = {"pt": 46.0, "eta": 0.2, "y": 0.2, "phi": phi1, "m": 0.10566, "q": 1, "w": 1.0}
            mu2 = {"pt": 45.0, "eta": -0.2, "y": -0.2, "phi": phi1 + dphi, "m": 0.10566, "q": -1, "w": 0.98}
            jets = []
            if idx % 2 == 0:
                pj = float(rng.uniform(-math.pi, math.pi))
                # Include soft jets < 20 GeV (PRL Fig. 2 uses all recJets without pT > 20 cut)
                jets = [{"pt": float(rng.uniform(10.0, 28.0)), "eta": 0.5, "phi": pj, "w": 1.0}]
            evs.append({"weight": 1.0, "muons": [mu1, mu2], "jets": jets})

        data_acc = accumulate_fig2_events(evs[:60], collect_muon_pairs=True)
        mc_acc = accumulate_fig2_events(evs[40:])
        zb_events = [
            [{"pt": float(pt), "eta": 0.4, "phi": 0.5, "w": 1.0}] if i % 3 == 0 else []
            for i, pt in enumerate(np.linspace(8.0, 20.0, 30))
        ]
        mix_stats = compute_zb_mix_fig2_baseline(zb_events, muon_pairs=data_acc["muon_pairs"])
        self.assertGreater(mix_stats["mean"], 1.0)
        self.assertLess(mix_stats["mean"], 10.0)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            res = plot_prl_fig2_profile(data_acc, mc_acc, mix_stats, tpath)
            self.assertEqual(len(res["plots"]), 1)
            for fn in (
                "prl_fig2_leadpt_vs_ptz.png",
                "prl_fig2_profile.npz",
                "prl_fig2_profile_summary.json",
            ):
                self.assertTrue((tpath / fn).exists(), f"Missing {fn}")
            rc = fig2_main(["--replot-only", str(tpath / "prl_fig2_profile.npz"), "--out-dir", str(tpath / "replot")])
            self.assertEqual(rc, 0)
            self.assertTrue((tpath / "replot" / "prl_fig2_leadpt_vs_ptz.png").exists())


if __name__ == "__main__":
    unittest.main()
