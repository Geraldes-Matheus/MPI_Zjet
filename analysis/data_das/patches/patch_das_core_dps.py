#!/usr/bin/env python3
"""
patch_das_core_dps.py -- Idempotent patches for DasAnalysisSystem Core (`feature/DPS-v2`).

Applies the Etapa 3A fixes to:
  1. JetObservables/bin/applyDPSskim.cc
  2. JetObservables/bin/applyEventMixing.cc
  3. JetObservables/bin/applyPVshift.cc
  4. JetObservables/bin/getDPSobservable.cc
  5. Ntupliser/plugins/Parameters.cc, Ntupliser.cc, python/Ntupliser_cfg.py (if not yet patched)
"""
from __future__ import annotations

import argparse
from pathlib import Path


def _replace_once(text: str, old: str, new: str, marker: str, label: str) -> tuple[str, bool]:
    if marker in text:
        return text, False
    if old not in text:
        raise ValueError(f"Expected target snippet not found in {label}: {old[:80]!r}")
    return text.replace(old, new, 1), True


def patch_apply_dps_skim(core_dir: Path, dry_run: bool = False) -> list[str]:
    p = core_dir / "JetObservables" / "bin" / "applyDPSskim.cc"
    txt = p.read_text(encoding="utf-8")
    changes = []

    txt, ch = _replace_once(
        txt,
        'bool applyJetCut(const vector<RecJet>& recJets) {\n'
        '    for (const RecJet& recJet : recJets) {\n'
        '        if (recJet.AbsRap() > 2.0) continue;\n'
        '        if (recJet.CorrPt() < 20) return false;\n'
        '    }\n'
        '    return true;\n'
        '}',
        'bool applyJetCut(const vector<RecJet>& recJets) {\n'
        '    for (const RecJet& recJet : recJets) {\n'
        '        if (recJet.AbsRap() > 2.0) continue;\n'
        '        if (recJet.CorrPt() < 20) return false;\n'
        '    }\n'
        '    return true;\n'
        '}\n\n'
        '// DPS_V2: true Z+0j veto (rejects events with any jet pT >= ptMax in |y| < absRapMax)\n'
        'bool applyJetVeto(const vector<RecJet>& recJets, double ptMax = 20.0, double absRapMax = 2.0) {\n'
        '    for (const RecJet& recJet : recJets) {\n'
        '        if (recJet.AbsRap() < absRapMax && recJet.CorrPt() >= ptMax) return false;\n'
        '    }\n'
        '    return true;\n'
        '}',
        "bool applyJetVeto(",
        str(p),
    )
    if ch:
        changes.append("applyJetVeto")

    txt, ch = _replace_once(
        txt,
        'bool applyZCut(const vector<RecMuon>& recMuons) {\n'
        '    if (recMuons.size() < 2) return false;\n'
        '    auto dimuon = recMuons[0] + recMuons[1];\n'
        '    return dimuon.CorrP4().M() >= 60 && dimuon.CorrP4().M() <= 120;\n'
        '}',
        '// DPS_V2: sort muons by CorrPt descending before forming dimuon\n'
        'bool applyZCut(const vector<RecMuon>& recMuons) {\n'
        '    if (recMuons.size() < 2) return false;\n'
        '    vector<RecMuon> muons = recMuons;\n'
        '    sort(muons.begin(), muons.end(), [](const RecMuon& a, const RecMuon& b) {\n'
        '        return a.CorrPt() > b.CorrPt();\n'
        '    });\n'
        '    auto dimuon = muons[0] + muons[1];\n'
        '    return dimuon.CorrP4().M() >= 60 && dimuon.CorrP4().M() <= 120;\n'
        '}',
        "DPS_V2: sort muons by CorrPt descending before forming dimuon",
        str(p),
    )
    if ch:
        changes.append("applyZCut_sort")

    txt, ch = _replace_once(
        txt,
        'bool applyCleanJets(const vector<RecJet>& recJets, const vector<RecMuon>& recMuons) {\n'
        '    if (recMuons.size() < 2) return true; // No need to clean jets if there are no two muons\n'
        '    const auto& mu1 = recMuons[0];\n'
        '    const auto& mu2 = recMuons[1];\n\n'
        '    vector<RecJet> selectedRecJets;\n'
        '    for (const auto& jet : recJets) {\n'
        '        double dR_jet_mu1 = ROOT::Math::VectorUtil::DeltaR(jet.CorrP4(), mu1.CorrP4());\n'
        '        double dR_jet_mu2 = ROOT::Math::VectorUtil::DeltaR(jet.CorrP4(), mu2.CorrP4());\n\n'
        '        if (dR_jet_mu1 > 0.5 && dR_jet_mu2 > 0.5) {',
        '// DPS_V2: sort muons by CorrPt descending and match AK4PFchs R=0.4 cleaning\n'
        'bool applyCleanJets(const vector<RecJet>& recJets, const vector<RecMuon>& recMuons) {\n'
        '    if (recMuons.size() < 2) return true;\n'
        '    vector<RecMuon> muons = recMuons;\n'
        '    sort(muons.begin(), muons.end(), [](const RecMuon& a, const RecMuon& b) {\n'
        '        return a.CorrPt() > b.CorrPt();\n'
        '    });\n'
        '    const auto& mu1 = muons[0];\n'
        '    const auto& mu2 = muons[1];\n\n'
        '    vector<RecJet> selectedRecJets;\n'
        '    for (const auto& jet : recJets) {\n'
        '        double dR_jet_mu1 = ROOT::Math::VectorUtil::DeltaR(jet.CorrP4(), mu1.CorrP4());\n'
        '        double dR_jet_mu2 = ROOT::Math::VectorUtil::DeltaR(jet.CorrP4(), mu2.CorrP4());\n\n'
        '        if (dR_jet_mu1 > 0.4 && dR_jet_mu2 > 0.4) {',
        "DPS_V2: sort muons by CorrPt descending and match AK4PFchs R=0.4 cleaning",
        str(p),
    )
    if ch:
        changes.append("applyCleanJets_dR04")

    txt, ch = _replace_once(
        txt,
        'config.get_child("skim.DPS.selection")',
        'config.get_child("skims.DPS.selection")',
        'config.get_child("skims.DPS.selection")',
        str(p),
    )
    if ch:
        changes.append("skims_path_fix")

    txt, ch = _replace_once(
        txt,
        '        if (scenario == "jetcut") {\n'
        '            selectionFuncs.push_back([&] { return applyJetCut(*recJets); });\n'
        '        }',
        '        if (scenario == "jetcut") {\n'
        '            selectionFuncs.push_back([&] { return applyJetCut(*recJets); });\n'
        '        }\n'
        '        else if (scenario == "jetveto") {\n'
        '            selectionFuncs.push_back([&] { return applyJetVeto(*recJets); });\n'
        '        }',
        'scenario == "jetveto"',
        str(p),
    )
    if ch:
        changes.append("scenario_jetveto")

    txt, ch = _replace_once(
        txt,
        '"Indicate selection scenario(s) (jetcut, Zcut, Muoncut, CleanJets)"',
        '"Indicate selection scenario(s) (jetcut, jetveto, Zcut, Muoncut, CleanJets)"',
        '(jetcut, jetveto, Zcut, Muoncut, CleanJets)',
        str(p),
    )
    if ch:
        changes.append("options_help")

    if changes and not dry_run:
        p.write_text(txt, encoding="utf-8")
    return changes


def patch_apply_event_mixing(core_dir: Path, dry_run: bool = False) -> list[str]:
    p = core_dir / "JetObservables" / "bin" / "applyEventMixing.cc"
    txt = p.read_text(encoding="utf-8")
    changes = []

    txt, ch = _replace_once(
        txt,
        'template<class Jet>\nbool overlappingJets (const vector<Jet>& jets)\n{\n'
        '    for (size_t i = 0; i < jets.size(); ++i) {\n'
        '        for (size_t j = i + 1; j < jets.size(); ++j) {\n'
        '            if (DeltaR(jets[i].p4, jets[j].p4) < 0.4)\n'
        '                return true;\n'
        '        }\n'
        '    }\n'
        '    return false;\n'
        '}',
        'template<class Jet>\nbool overlappingJets (const vector<Jet>& jets)\n{\n'
        '    for (size_t i = 0; i < jets.size(); ++i) {\n'
        '        for (size_t j = i + 1; j < jets.size(); ++j) {\n'
        '            if (DeltaR(jets[i].p4, jets[j].p4) < 0.4)\n'
        '                return true;\n'
        '        }\n'
        '    }\n'
        '    return false;\n'
        '}\n\n'
        '// DPS_V2: veto muon-jet overlap between Z-side muons and dijet-side jets (no retry)\n'
        'template<class Jet, class Muon>\n'
        'bool overlappingMuonJets (const vector<Jet>& jets, const vector<Muon>& muons, double minDR = 0.4)\n'
        '{\n'
        '    const size_t nMu = min<size_t>(2, muons.size());\n'
        '    for (size_t i = 0; i < nMu; ++i) {\n'
        '        for (const auto& jet : jets) {\n'
        '            if (DeltaR(jet.p4, muons[i].p4) < minDR)\n'
        '                return true;\n'
        '        }\n'
        '    }\n'
        '    return false;\n'
        '}',
        "bool overlappingMuonJets",
        str(p),
    )
    if ch:
        changes.append("overlappingMuonJets")

    txt, ch = _replace_once(
        txt,
        '    Long64_t nAttempted = 0;\n',
        '    Long64_t nAttempted = 0;\n    Long64_t nMuonJetVeto = 0;\n',
        "nMuonJetVeto",
        str(p),
    )
    if ch:
        changes.append("nMuonJetVeto_counter")

    txt, ch = _replace_once(
        txt,
        '                if (reject)\n'
        '                    continue;\n'
        '            }\n\n'
        '            if (recMuons1 && recMuons2) {',
        '                if (reject)\n'
        '                    continue;\n'
        '                if (recMuons1 && recMuons1->size() >= 2 && strategy != RemovalStrategy::None) {\n'
        '                    if (overlappingMuonJets(*recJets1, *recMuons1, 0.4)) {\n'
        '                        ++nMuonJetVeto;\n'
        '                        continue;\n'
        '                    }\n'
        '                }\n'
        '            }\n\n'
        '            if (recMuons1 && recMuons2) {',
        "overlappingMuonJets(*recJets1, *recMuons1, 0.4)",
        str(p),
    )
    if ch:
        changes.append("muon_jet_veto_in_loop")

    txt, ch = _replace_once(
        txt,
        '    cout << "Event-mixing efficiency = " << efficiency << "%." << endl;',
        '    cout << "Event-mixing efficiency = " << efficiency << "%." << endl;\n'
        '    cout << "Muon-jet overlap vetoed pairs = " << nMuonJetVeto << "." << endl;',
        "Muon-jet overlap vetoed pairs",
        str(p),
    )
    if ch:
        changes.append("muon_jet_veto_log")

    if changes and not dry_run:
        p.write_text(txt, encoding="utf-8")
    return changes


def patch_apply_pv_shift(core_dir: Path, dry_run: bool = False) -> list[str]:
    p = core_dir / "JetObservables" / "bin" / "applyPVshift.cc"
    txt = p.read_text(encoding="utf-8")
    changes = []

    txt, ch = _replace_once(
        txt,
        '        const auto vertexZ = recPVs->front().location.z();',
        '        if (!recPVs || recPVs->empty()) continue;\n'
        '        const auto vertexZ = recPVs->front().location.z();',
        "if (!recPVs || recPVs->empty()) continue;",
        str(p),
    )
    if ch:
        changes.append("guard_recPVs")

    txt, ch = _replace_once(
        txt,
        '        if (isMC) {\n            const auto genVertexZ = genPVs->front().location.z();',
        '        if (isMC) {\n            if (!genPVs || genPVs->empty()) continue;\n'
        '            const auto genVertexZ = genPVs->front().location.z();',
        "if (!genPVs || genPVs->empty()) continue;",
        str(p),
    )
    if ch:
        changes.append("guard_genPVs")

    if changes and not dry_run:
        p.write_text(txt, encoding="utf-8")
    return changes


def patch_get_dps_observable(core_dir: Path, dry_run: bool = False) -> list[str]:
    p = core_dir / "JetObservables" / "bin" / "getDPSobservable.cc"
    txt = p.read_text(encoding="utf-8")
    changes = []

    txt, ch = _replace_once(
        txt,
        '#include <algorithm>' if '#include <algorithm>' in txt else '#include <cassert>',
        '#include <algorithm>\n#include <cassert>',
        '#include <algorithm>',
        str(p),
    )
    if ch:
        changes.append("include_algorithm")

    txt, ch = _replace_once(
        txt,
        'struct PhysRevD_93_054019 {\n'
        '    string name;\n'
        '    double minjetpt;\n'
        '    unique_ptr<TH1F> h_delta_pt_rel;\n'
        '    unique_ptr<TH1F> h_delta_S;\n'
        '    unique_ptr<TH1F> h_jet_multiplicity;\n'
        '    PhysRevD_93_054019(string name_in, double minjetpt_in) :\n'
        '        name(name_in), minjetpt(minjetpt_in) {',
        'struct PhysRevD_93_054019 {\n'
        '    string name;\n'
        '    double minjetpt;\n'
        '    bool exact_two_jets;\n'
        '    unique_ptr<TH1F> h_delta_pt_rel;\n'
        '    unique_ptr<TH1F> h_delta_S;\n'
        '    unique_ptr<TH1F> h_jet_multiplicity;\n'
        '    PhysRevD_93_054019(string name_in, double minjetpt_in, bool exact_two_jets_in = false) :\n'
        '        name(name_in), minjetpt(minjetpt_in), exact_two_jets(exact_two_jets_in) {',
        "bool exact_two_jets;",
        str(p),
    )
    if ch:
        changes.append("prd_exact_two_jets")

    txt, ch = _replace_once(
        txt,
        '            if (jet.CorrPt() > 20.0 && fabs(jet.AbsRap()) < 2.0)',
        '            if (jet.CorrPt() > minjetpt && fabs(jet.AbsRap()) < 2.0)',
        'jet.CorrPt() > minjetpt',
        str(p),
    )
    if ch:
        changes.append("prd_use_minjetpt")

    txt, ch = _replace_once(
        txt,
        '        // Fill DPS observables if there are at least two jets\n'
        '        if (selectedJets.size() >= 2) {',
        '        // Fill DPS observables (eq2 or ge2)\n'
        '        if (exact_two_jets ? (selectedJets.size() == 2) : (selectedJets.size() >= 2)) {',
        'exact_two_jets ? (selectedJets.size() == 2)',
        str(p),
    )
    if ch:
        changes.append("prd_eq2_ge2_branch")

    txt, ch = _replace_once(
        txt,
        '                double delta_S = acos(dot_product_T / (dimuon.CorrPt() * dijet.CorrPt()));',
        '                double cos_ds = std::clamp(dot_product_T / (dimuon.CorrPt() * dijet.CorrPt()), -1.0, 1.0);\n'
        '                double delta_S = acos(cos_ds);',
        'std::clamp(dot_product_T',
        str(p),
    )
    if ch:
        changes.append("clamp_acos")

    txt, ch = _replace_once(
        txt,
        '        h_leadingjet_pt_vs_y = make_unique<TH2F>(\n'
        '            "leadingjet_pt_vs_y",\n'
        '            "Leading Jet p_{T} vs Rapidity;p_{T,jet1} [GeV];y_{jet1}",\n'
        '            50, 0, 200,   // x-axis: pT bins\n'
        '            50, -5, 5 // y-axis: rapidity\n'
        '        );\n\n    }',
        '        h_leadingjet_pt_vs_y = make_unique<TH2F>(\n'
        '            "leadingjet_pt_vs_y",\n'
        '            "Leading Jet p_{T} vs Rapidity;p_{T,jet1} [GeV];y_{jet1}",\n'
        '            50, 0, 200,   // x-axis: pT bins\n'
        '            50, -5, 5 // y-axis: rapidity\n'
        '        );\n'
        '        // DPS_V2: enable Sumw2 for weighted control plots\n'
        '        for (TH1* h : std::vector<TH1*>{h_ptZ.get(), h_m_dimuon.get(), h_pt_jets.get(), h_pt_muons.get(),\n'
        '                                        h_deltaR_Z_jets.get(), h_deltaR_muon_jets.get(),\n'
        '                                        h_jet_pt_vs_y.get(), h_leadingjet_pt_vs_y.get()}) {\n'
        '            if (h) h->Sumw2();\n'
        '        }\n    }',
        "DPS_V2: enable Sumw2 for weighted control plots",
        str(p),
    )
    if ch:
        changes.append("control_sumw2")

    txt, ch = _replace_once(
        txt,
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
        '        }',
        '        // DPS_V2: pass event weight w to all control histograms\n'
        '        h_ptZ->Fill(dimuon.CorrPt(), w);\n'
        '        h_m_dimuon->Fill(dimuon.CorrP4().M(), w);\n'
        '        for (auto& mu : muons) {\n'
        '            h_pt_muons->Fill(mu.CorrPt(), w);\n'
        '        }\n'
        '        if (!jets.empty()) {\n'
        '            vector<RecJet> sortedJets = jets;\n'
        '            std::sort(sortedJets.begin(), sortedJets.end(),\n'
        '                      [](const RecJet& a, const RecJet& b) { return a.CorrPt() > b.CorrPt(); });\n'
        '            for (auto& jet : sortedJets) {\n'
        '                h_pt_jets->Fill(jet.CorrPt(), w);\n'
        '                double dR_Zj = ROOT::Math::VectorUtil::DeltaR(dimuon.CorrP4(), jet.CorrP4());\n'
        '                h_deltaR_Z_jets->Fill(dR_Zj, w);\n'
        '                for (auto& mu : muons) {\n'
        '                    double dR_muj = ROOT::Math::VectorUtil::DeltaR(mu.CorrP4(), jet.CorrP4());\n'
        '                    h_deltaR_muon_jets->Fill(dR_muj, w);\n'
        '                }\n'
        '                h_jet_pt_vs_y->Fill(jet.CorrPt(), jet.AbsRap(), w);\n'
        '            }\n'
        '            const auto& leadingJet = sortedJets.front();\n'
        '            h_leadingjet_pt_vs_y->Fill(leadingJet.CorrPt(), leadingJet.AbsRap(), w);\n'
        '        }',
        "DPS_V2: pass event weight w to all control histograms",
        str(p),
    )
    if ch:
        changes.append("control_weighted_fill")

    txt, ch = _replace_once(
        txt,
        '    PhysRevD_93_054019 prd_plots_inclusive("PhysRevD_inclusive", 20.0);\n'
        '    PhysRevD_93_054019 prd_plots_zpt_cut("PhysRevD_Zpt_LT_10", 20.0);',
        '    PhysRevD_93_054019 prd_plots_inclusive("PhysRevD_inclusive", 20.0, false);\n'
        '    PhysRevD_93_054019 prd_plots_zpt_cut("PhysRevD_Zpt_LT_10", 20.0, false);\n'
        '    PhysRevD_93_054019 prd_ge2_cz20("PhysRevD_ge2_cz20", 20.0, false);\n'
        '    PhysRevD_93_054019 prd_ge2_cz5("PhysRevD_ge2_cz5", 20.0, false);\n'
        '    PhysRevD_93_054019 prd_ge2_cz2("PhysRevD_ge2_cz2", 20.0, false);\n'
        '    PhysRevD_93_054019 prd_eq2_incl("PhysRevD_eq2_incl", 20.0, true);\n'
        '    PhysRevD_93_054019 prd_eq2_cz20("PhysRevD_eq2_cz20", 20.0, true);\n'
        '    PhysRevD_93_054019 prd_eq2_cz10("PhysRevD_eq2_cz10", 20.0, true);\n'
        '    PhysRevD_93_054019 prd_eq2_cz5("PhysRevD_eq2_cz5", 20.0, true);\n'
        '    PhysRevD_93_054019 prd_eq2_cz2("PhysRevD_eq2_cz2", 20.0, true);',
        "prd_eq2_cz20",
        str(p),
    )
    if ch:
        changes.append("prd_5cuts_eq2_ge2_init")

    txt, ch = _replace_once(
        txt,
        '            if (m_dimuon > 60.0 && m_dimuon < 120.0) {\n'
        '                prd_plots_inclusive.Fill(dimuon, *recJets, w_event);\n'
        '                if (dimuon.CorrPt() < 10.0) {\n'
        '                    prd_plots_zpt_cut.Fill(dimuon, *recJets, w_event);\n'
        '                }\n'
        '            }',
        '            if (m_dimuon > 60.0 && m_dimuon < 120.0) {\n'
        '                const double ptz = dimuon.CorrPt();\n'
        '                prd_plots_inclusive.Fill(dimuon, *recJets, w_event);\n'
        '                prd_eq2_incl.Fill(dimuon, *recJets, w_event);\n'
        '                if (ptz < 20.0) { prd_ge2_cz20.Fill(dimuon, *recJets, w_event); prd_eq2_cz20.Fill(dimuon, *recJets, w_event); }\n'
        '                if (ptz < 10.0) { prd_plots_zpt_cut.Fill(dimuon, *recJets, w_event); prd_eq2_cz10.Fill(dimuon, *recJets, w_event); }\n'
        '                if (ptz < 5.0)  { prd_ge2_cz5.Fill(dimuon, *recJets, w_event); prd_eq2_cz5.Fill(dimuon, *recJets, w_event); }\n'
        '                if (ptz < 2.0)  { prd_ge2_cz2.Fill(dimuon, *recJets, w_event); prd_eq2_cz2.Fill(dimuon, *recJets, w_event); }\n'
        '            }',
        "prd_eq2_cz20.Fill(",
        str(p),
    )
    if ch:
        changes.append("prd_5cuts_eq2_ge2_fill")

    txt, ch = _replace_once(
        txt,
        '    prd_plots_inclusive.Write(fOut);\n'
        '    prd_plots_zpt_cut.Write(fOut);',
        '    prd_plots_inclusive.Write(fOut);\n'
        '    prd_plots_zpt_cut.Write(fOut);\n'
        '    prd_ge2_cz20.Write(fOut);\n'
        '    prd_ge2_cz5.Write(fOut);\n'
        '    prd_ge2_cz2.Write(fOut);\n'
        '    prd_eq2_incl.Write(fOut);\n'
        '    prd_eq2_cz20.Write(fOut);\n'
        '    prd_eq2_cz10.Write(fOut);\n'
        '    prd_eq2_cz5.Write(fOut);\n'
        '    prd_eq2_cz2.Write(fOut);',
        "prd_eq2_cz20.Write(fOut);",
        str(p),
    )
    if ch:
        changes.append("prd_5cuts_eq2_ge2_write")

    if changes and not dry_run:
        p.write_text(txt, encoding="utf-8")
    return changes


def patch_ntupliser_ul17_compat(core_dir: Path, dry_run: bool = False) -> list[str]:
    changes = []
    p_par = core_dir / "Ntupliser" / "plugins" / "Parameters.cc"
    if p_par.exists():
        txt = p_par.read_text(encoding="utf-8")
        txt, ch = _replace_once(
            txt,
            "        lheEventToken = iCc<LHEEventProduct,InEvent>(lheLabel);\n",
            "        if (genWgts)\n            lheEventToken = iCc<LHEEventProduct,InEvent>(lheLabel);\n",
            "if (genWgts)\n            lheEventToken",
            str(p_par),
        )
        if ch:
            changes.append("Parameters.lheEventToken")
            if not dry_run:
                p_par.write_text(txt, encoding="utf-8")

    p_nt = core_dir / "Ntupliser" / "plugins" / "Ntupliser.cc"
    if p_nt.exists():
        txt = p_nt.read_text(encoding="utf-8")
        txt, ch = _replace_once(
            txt,
            "        iEvent.getByToken(p.lheEventToken, lheEvent);",
            "        if (p.genWgts) iEvent.getByToken(p.lheEventToken, lheEvent);",
            "if (p.genWgts) iEvent.getByToken(p.lheEventToken, lheEvent);",
            str(p_nt),
        )
        if ch:
            changes.append("Ntupliser.lheEvent")
            if not dry_run:
                p_nt.write_text(txt, encoding="utf-8")

    p_cfg = core_dir / "Ntupliser" / "python" / "Ntupliser_cfg.py"
    if p_cfg.exists():
        txt = p_cfg.read_text(encoding="utf-8")
        txt, ch = _replace_once(
            txt,
            '            "keep status >= 20 && status < 30",',
            '            "keep status >= 20 && status < 30",\n'
            '            "keep status >= 30 && status < 40",',
            '"keep status >= 30 && status < 40"',
            str(p_cfg),
        )
        if ch:
            changes.append("Ntupliser_cfg.status30_39")
            if not dry_run:
                p_cfg.write_text(txt, encoding="utf-8")

    return changes


def apply_all_patches(core_dir: Path, dry_run: bool = False) -> dict[str, list[str]]:
    return {
        "applyDPSskim.cc": patch_apply_dps_skim(core_dir, dry_run=dry_run),
        "applyEventMixing.cc": patch_apply_event_mixing(core_dir, dry_run=dry_run),
        "applyPVshift.cc": patch_apply_pv_shift(core_dir, dry_run=dry_run),
        "getDPSobservable.cc": patch_get_dps_observable(core_dir, dry_run=dry_run),
        "Ntupliser": patch_ntupliser_ul17_compat(core_dir, dry_run=dry_run),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Apply Etapa 3A patches to DasAnalysisSystem Core.")
    ap.add_argument("--core-dir", required=True, type=Path, help="Path to DasAnalysisSystem/Core")
    ap.add_argument("--dry-run", action="store_true", help="Check patches without writing files")
    args = ap.parse_args(argv)

    res = apply_all_patches(args.core_dir, dry_run=args.dry_run)
    for fname, chs in res.items():
        status = ", ".join(chs) if chs else "already up-to-date"
        print(f"  {fname:24s}: {status}")


if __name__ == "__main__":
    main()
