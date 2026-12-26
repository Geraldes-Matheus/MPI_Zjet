// =============================================================================
// shower_minnlo_cp5_truth_v2.cc
//
// Versao v2 do gerador Truth Tagging em MiNNLO + Pythia8 (Tune oficial CMS CP5
// + PowhegHooks nFinal=-1, MPIveto=0), mantendo shower_minnlo_cp5_truth.cc intacto:
//   1. Rastreamento via pythia.partonSystems + motherList() (reduz origin==0 de ~15.8% -> ~0.16%).
//   2. Multi-selecao em memoria no mesmo evento Pythia8:
//      - default    -> <prefix>.cat.txt         (Z 60..120 pT>20, charged anti-kt R=0.5 |eta|<2.0)
//      - common_prl -> <prefix>.prl.cat.txt     (Z 66..116 pT>27, charged pT>0.5 |eta|<2.4 anti-kt R=0.4 area_sub |y|<2.0)
//      - ak4_full   -> <prefix>.ak4full.cat.txt (Z 60..120 pT>20, todas visiveis sem nu/mu anti-kt R=0.4 |eta|<2.0)
//   3. 22 colunas por evento >=2j:
//      weight ptz njets frac1_dr frac2_dr frac1_sys frac2_sys n_mpi_eta2 max_pt_mpi_eta2
//      dptrel ds dphijj pt2_mpi_eta2 same_mpi pt3 f_mpi_j3
//      dphi_Zj1 dphi_Zj2 dptrel_Zjj dphi_Zjprim dptrel_Zjprim dphi_jprim_jsec
//
// Compilacao:
//   LINK_FASTJET=1 bash mc_generation/pythia8/scripts/compile_shower_minnlo_cp5.sh \
//     mc_generation/pythia8/src/shower_minnlo_cp5_truth_v2.cc \
//     mc_generation/pythia8/bin/shower_minnlo_cp5_truth_v2
// =============================================================================

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/PowhegHooks.h"
#include "fastjet/AreaDefinition.hh"
#include "fastjet/ClusterSequence.hh"
#include "fastjet/ClusterSequenceArea.hh"
#include "fastjet/GhostedAreaSpec.hh"
#include "fastjet/PseudoJet.hh"
#include "fastjet/Selector.hh"
#include "fastjet/tools/JetMedianBackgroundEstimator.hh"
#include "fastjet/tools/Subtractor.hh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace Pythia8;

static bool isChargedStable(int pid) {
    const int a = std::abs(pid);
    return a == 11 || a == 13 || a == 211 || a == 321 || a == 2212 ||
           a == 3222 || a == 3112 || a == 3312 || a == 3334;
}

static bool isNeutrino(int pid) {
    const int a = std::abs(pid);
    return a == 12 || a == 14 || a == 16;
}

static double deltaPhi(double phi1, double phi2) {
    return std::fabs(std::remainder(phi1 - phi2, 2.0 * M_PI));
}

static double deltaR(const Particle& a, const Particle& b) {
    const double dphi = deltaPhi(a.phi(), b.phi());
    const double deta = a.eta() - b.eta();
    return std::sqrt(dphi * dphi + deta * deta);
}

static int traceOriginPartonSys(
    const Event& event,
    int idx,
    const std::unordered_map<int, int>& sysMap,
    std::unordered_map<int, int>& memo
) {
    auto mit = memo.find(idx);
    if (mit != memo.end()) return mit->second;

    std::unordered_set<int> visited;
    int cur = idx;
    int res_sys = -1;
    for (int step = 0; step < 200; ++step) {
        if (cur <= 2 || cur >= event.size() || !visited.insert(cur).second) break;
        auto it = sysMap.find(cur);
        if (it != sysMap.end()) {
            res_sys = it->second;
            break;
        }
        const auto& p = event[cur];
        const int st = std::abs(p.status());
        std::vector<int> moms = p.motherList();
        if (moms.empty()) break;
        if (moms.size() == 1) {
            cur = moms[0];
        } else {
            double best_dr_hard = 1e18, best_dr_any = 1e18;
            int best_hard = -1, best_any = -1;
            for (int m : moms) {
                if (m <= 0 || m >= event.size()) continue;
                const double dr = deltaR(p, event[m]);
                if (dr < best_dr_any) { best_dr_any = dr; best_any = m; }
                if ((st < 70 || event[m].pT() > 0.5) && dr < best_dr_hard) {
                    best_dr_hard = dr;
                    best_hard = m;
                }
            }
            cur = (best_hard > 0) ? best_hard : best_any;
            if (cur <= 0) break;
        }
    }
    memo[idx] = res_sys;
    return res_sys;
}

struct JetInfo {
    double pt, eta, phi, px, py;
    std::vector<int> const_indices;
};

struct BranchAcc {
    double nz_w[5]  = {0, 0, 0, 0, 0}, nz_w2[5] = {0, 0, 0, 0, 0};
    long   nz_n[5]  = {0, 0, 0, 0, 0};
    double n0_w[5]  = {0, 0, 0, 0, 0}, n0_w2[5] = {0, 0, 0, 0, 0};
    double n1_w[5]  = {0, 0, 0, 0, 0}, n1_w2[5] = {0, 0, 0, 0, 0};
    long   n_ge2j = 0;
};

static void recordBranchAndWrite(
    const Event& event,
    const Vec4& pZ,
    double w,
    const std::vector<JetInfo>& jets,
    const std::vector<Vec4>& mpiPartons,
    int nMpiEta2,
    double maxPtMpiEta2,
    double pt2MpiEta2,
    const std::unordered_map<int, int>& sysMap,
    std::unordered_map<int, int>& sysMemo,
    const double cuts[5],
    BranchAcc& acc,
    std::ofstream& out
) {
    const double w2 = w * w;
    const double ptz = pZ.pT();
    const int nj = static_cast<int>(jets.size());
    for (int c = 0; c < 5; ++c) {
        if (ptz < cuts[c]) {
            acc.nz_w[c] += w;
            acc.nz_w2[c] += w2;
            ++acc.nz_n[c];
            if (nj == 0) { acc.n0_w[c] += w; acc.n0_w2[c] += w2; }
            if (nj == 1) { acc.n1_w[c] += w; acc.n1_w2[c] += w2; }
        }
    }
    if (nj < 2) return;

    double frac_dr[2] = {0.0, 0.0};
    for (int k = 0; k < 2; ++k) {
        double s = 0.0;
        for (const auto& p : mpiPartons) {
            const double dphi = deltaPhi(jets[k].phi, p.phi());
            const double deta = jets[k].eta - p.eta();
            if (std::sqrt(dphi * dphi + deta * deta) < 0.5) s += p.pT();
        }
        frac_dr[k] = (jets[k].pt > 0.0) ? (s / jets[k].pt) : 0.0;
    }

    auto jetSysStats = [&](const JetInfo& ji, int& dom_sys) -> double {
        double sum_pt = 0.0, mpi_pt = 0.0;
        std::map<int, double> pt_by_sys;
        for (int idx : ji.const_indices) {
            const double cpt = event[idx].pT();
            sum_pt += cpt;
            const int s = traceOriginPartonSys(event, idx, sysMap, sysMemo);
            if (s >= 1) mpi_pt += cpt;
            if (s >= 0) pt_by_sys[s] += cpt;
        }
        dom_sys = -1;
        double best_p = -1.0;
        for (const auto& kv : pt_by_sys) {
            if (kv.second > best_p) { best_p = kv.second; dom_sys = kv.first; }
        }
        return (sum_pt > 0.0) ? (mpi_pt / sum_pt) : 0.0;
    };

    int dom1 = -1, dom2 = -1, dom3 = -1;
    const double fsys1 = jetSysStats(jets[0], dom1);
    const double fsys2 = jetSysStats(jets[1], dom2);
    const double pt3 = (nj >= 3) ? jets[2].pt : 0.0;
    const double fsys3 = (nj >= 3) ? jetSysStats(jets[2], dom3) : -1.0;

    int same_mpi = -1;
    if (fsys1 > 0.5 && fsys2 > 0.5 && dom1 >= 1 && dom2 >= 1) {
        same_mpi = (dom1 == dom2) ? 1 : 0;
    }

    const double sx = jets[0].px + jets[1].px;
    const double sy = jets[0].py + jets[1].py;
    const double ptjj = std::sqrt(sx * sx + sy * sy);
    const double dptrel = ptjj / (jets[0].pt + jets[1].pt);
    const double dphijj = deltaPhi(jets[0].phi, jets[1].phi);
    double ds = -1.0;
    if (ptz * ptjj > 1e-9) {
        const double cosd = (pZ.px() * sx + pZ.py() * sy) / (ptz * ptjj);
        ds = std::acos(std::max(-1.0, std::min(1.0, cosd)));
    }

    const double zphi = pZ.phi();
    const double dphi_Zj1 = deltaPhi(zphi, jets[0].phi);
    const double dphi_Zj2 = deltaPhi(zphi, jets[1].phi);
    const double dptrel_Zjj = (ptz + ptjj > 1e-9)
        ? std::sqrt(std::pow(pZ.px() + sx, 2) + std::pow(pZ.py() + sy, 2)) / (ptz + ptjj)
        : -1.0;

    double dphi_Zjprim = -1.0, dptrel_Zjprim = -1.0, dphi_jprim_jsec = -1.0;
    const bool m1 = fsys1 > 0.5, m2 = fsys2 > 0.5;
    if (m1 != m2) {
        const JetInfo& j_prim = m1 ? jets[1] : jets[0];
        const JetInfo& j_sec  = m1 ? jets[0] : jets[1];
        dphi_Zjprim = deltaPhi(zphi, j_prim.phi);
        dptrel_Zjprim = std::sqrt(std::pow(pZ.px() + j_prim.px, 2) + std::pow(pZ.py() + j_prim.py, 2)) / (ptz + j_prim.pt);
        dphi_jprim_jsec = deltaPhi(j_prim.phi, j_sec.phi);
    }

    out << w << " " << ptz << " " << nj << " "
        << frac_dr[0] << " " << frac_dr[1] << " "
        << fsys1 << " " << fsys2 << " "
        << nMpiEta2 << " " << maxPtMpiEta2 << " "
        << dptrel << " " << ds << " " << dphijj << " "
        << pt2MpiEta2 << " " << same_mpi << " " << pt3 << " " << fsys3 << " "
        << dphi_Zj1 << " " << dphi_Zj2 << " " << dptrel_Zjj << " "
        << dphi_Zjprim << " " << dptrel_Zjprim << " " << dphi_jprim_jsec << "\n";
    ++acc.n_ge2j;
}

static void writeJsonBranch(std::ofstream& js, const char* cutNames[5], const BranchAcc& acc, const std::string& indent) {
    js << indent << "\"n_ge2j\": " << acc.n_ge2j << ",\n"
       << indent << "\"cuts\": [";
    for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << "\"" << cutNames[c] << "\"";
    js << "],\n" << indent << "\"nz_w\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << acc.nz_w[c];
    js << "],\n" << indent << "\"nz_w2\": ["; for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << acc.nz_w2[c];
    js << "],\n" << indent << "\"nz_n\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << acc.nz_n[c];
    js << "],\n" << indent << "\"n0_w\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << acc.n0_w[c];
    js << "],\n" << indent << "\"n0_w2\": ["; for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << acc.n0_w2[c];
    js << "],\n" << indent << "\"n1_w\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << acc.n1_w[c];
    js << "],\n" << indent << "\"n1_w2\": ["; for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << acc.n1_w2[c];
    js << "]";
}

int main(int argc, char* argv[]) {
    if (argc < 4 || argc > 5) {
        std::cerr << "Uso: " << argv[0] << " <lhe_file> <out_prefix> <seed> [max_events]\n";
        return 1;
    }

    const std::string lheFile   = argv[1];
    const std::string outPrefix = argv[2];
    const long seed             = std::atol(argv[3]);
    const long maxEvents        = (argc == 5) ? std::atol(argv[4]) : -1;

    if (seed < 1 || seed > 900000000) {
        std::cerr << "ERRO: seed fora do intervalo (1..900000000): " << seed << "\n";
        return 1;
    }

    Pythia pythia;
    Event& event = pythia.event;

    pythia.readString("Beams:frameType = 4");
    pythia.readString("Beams:LHEF = " + lheFile);
    pythia.readString("Next:numberShowInfo = 0");
    pythia.readString("Next:numberShowProcess = 0");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("Next:numberCount = 5000");

    // Tune oficial CMS CP5
    pythia.readString("Tune:pp = 14");
    pythia.readString("Tune:ee = 7");
    pythia.readString("MultipartonInteractions:ecmPow = 0.03344");
    pythia.readString("MultipartonInteractions:bProfile = 2");
    pythia.readString("MultipartonInteractions:pT0Ref = 1.41");
    pythia.readString("MultipartonInteractions:coreRadius = 0.7634");
    pythia.readString("MultipartonInteractions:coreFraction = 0.63");
    pythia.readString("ColourReconnection:range = 5.176");
    pythia.readString("SigmaTotal:zeroAXB = off");
    pythia.readString("SpaceShower:alphaSorder = 2");
    pythia.readString("SpaceShower:alphaSvalue = 0.118");
    pythia.readString("SigmaProcess:alphaSvalue = 0.118");
    pythia.readString("SigmaProcess:alphaSorder = 2");
    pythia.readString("MultipartonInteractions:alphaSvalue = 0.118");
    pythia.readString("MultipartonInteractions:alphaSorder = 2");
    pythia.readString("TimeShower:alphaSorder = 2");
    pythia.readString("TimeShower:alphaSvalue = 0.118");
    pythia.readString("SigmaTotal:mode = 0");
    pythia.readString("SigmaTotal:sigmaEl = 21.89");
    pythia.readString("SigmaTotal:sigmaTot = 100.309");
    pythia.readString("PDF:pSet = LHAPDF6:NNPDF31_nnlo_as_0118");

    // PowhegHooks
    pythia.readString("SpaceShower:pTmaxMatch = 2");
    pythia.readString("TimeShower:pTmaxMatch = 2");
    pythia.readString("POWHEG:nFinal = -1");
    pythia.readString("POWHEG:veto = 1");
    pythia.readString("POWHEG:pTdef = 1");
    pythia.readString("POWHEG:emitted = 0");
    pythia.readString("POWHEG:pTemt = 0");
    pythia.readString("POWHEG:pThard = 0");
    pythia.readString("POWHEG:vetoCount = 100");
    pythia.readString("POWHEG:MPIveto = 0");
    auto powhegHooks = std::make_shared<PowhegHooks>();
    pythia.setUserHooksPtr(powhegHooks);

    pythia.readString("PartonLevel:ISR = on");
    pythia.readString("PartonLevel:FSR = on");
    pythia.readString("HadronLevel:Hadronize = on");
    pythia.readString("PartonLevel:MPI = on");
    pythia.readString("Random:setSeed = on");
    pythia.readString("Random:seed = " + std::to_string(seed));

    if (!pythia.init()) {
        std::cerr << "ERRO: Pythia8 falhou ao inicializar!\n";
        return 1;
    }

    const char* cutNames[5] = {"incl", "cz20", "cz10", "cz5", "cz2"};
    const double cuts[5] = {1e30, 20.0, 10.0, 5.0, 2.0};
    BranchAcc acc_def, acc_prl, acc_ak4;

    const std::string hdr =
        "# weight ptz njets frac1_dr frac2_dr frac1_sys frac2_sys n_mpi_eta2 max_pt_mpi_eta2 "
        "dptrel ds dphijj pt2_mpi_eta2 same_mpi pt3 f_mpi_j3 "
        "dphi_Zj1 dphi_Zj2 dptrel_Zjj dphi_Zjprim dptrel_Zjprim dphi_jprim_jsec\n";

    std::ofstream f_def(outPrefix + ".cat.txt");
    std::ofstream f_prl(outPrefix + ".prl.cat.txt");
    std::ofstream f_ak4(outPrefix + ".ak4full.cat.txt");
    f_def << std::setprecision(8) << hdr;
    f_prl << std::setprecision(8) << hdr;
    f_ak4 << std::setprecision(8) << hdr;

    fastjet::JetDefinition jd_def(fastjet::antikt_algorithm, 0.5);
    fastjet::JetDefinition jd_ak4(fastjet::antikt_algorithm, 0.4);
    fastjet::AreaDefinition area_def(fastjet::active_area_explicit_ghosts, fastjet::GhostedAreaSpec(3.0, 1, 0.01));
    fastjet::JetMedianBackgroundEstimator bge(fastjet::SelectorAbsRapMax(2.0), fastjet::JetDefinition(fastjet::kt_algorithm, 0.4), area_def);
    fastjet::Subtractor sub(&bge);

    const double MAX_ABS_WEIGHT = 1.0e7;
    long nEvents = 0, nFailed = 0, nSpikes = 0;

    while (true) {
        if (maxEvents > 0 && nEvents >= maxEvents) break;
        if (!pythia.next()) {
            if (pythia.info.atEndOfFile()) break;
            ++nFailed;
            if (nFailed > 200) break;
            continue;
        }
        ++nEvents;

        const double w = pythia.info.weight();
        if (!std::isfinite(w) || std::fabs(w) > MAX_ABS_WEIGHT) {
            ++nSpikes;
            continue;
        }

        // Seleciona muons (>20 GeV, |eta|<2.5)
        std::vector<int> mu20;
        for (int i = 0; i < event.size(); ++i) {
            if (event[i].isFinal() && event[i].idAbs() == 13 && event[i].pT() > 20.0 && std::fabs(event[i].eta()) < 2.5)
                mu20.push_back(i);
        }
        if (mu20.size() != 2 || event[mu20[0]].id() + event[mu20[1]].id() != 0) continue;
        const Vec4 pZ = event[mu20[0]].p() + event[mu20[1]].p();
        const double m = pZ.mCalc();
        const bool pass_z_def = (m >= 60.0 && m <= 120.0);
        const bool pass_z_prl = (m >= 66.0 && m <= 116.0 && event[mu20[0]].pT() > 27.0 && event[mu20[1]].pT() > 27.0);
        if (!pass_z_def && !pass_z_prl) continue;

        // Pártons MPI (status 33/34) com |eta| < 2.0 (1o e 2o pT)
        std::vector<Vec4> mpiPartons;
        std::vector<double> mpiPtsEta2;
        for (int i = 0; i < event.size(); ++i) {
            const int st = std::abs(event[i].status());
            if ((st == 33 || st == 34) && event[i].isParton() && event[i].pT() > 1e-6) {
                mpiPartons.push_back(event[i].p());
                if (std::fabs(event[i].eta()) < 2.0) mpiPtsEta2.push_back(event[i].pT());
            }
        }
        std::sort(mpiPtsEta2.begin(), mpiPtsEta2.end(), std::greater<double>());
        const int nMpiEta2 = static_cast<int>(mpiPtsEta2.size());
        const double maxPtMpiEta2 = (nMpiEta2 >= 1) ? mpiPtsEta2[0] : 0.0;
        const double pt2MpiEta2 = (nMpiEta2 >= 2) ? mpiPtsEta2[1] : 0.0;

        // Mapa partonSystems -> iSys
        std::unordered_map<int, int> sysMap;
        std::unordered_map<int, int> sysMemo;
        const int nSys = pythia.partonSystems.sizeSys();
        for (int s = 0; s < nSys; ++s) {
            const int sz = pythia.partonSystems.sizeAll(s);
            for (int k = 0; k < sz; ++k) {
                const int idx = pythia.partonSystems.getAll(s, k);
                if (idx > 0 && sysMap.find(idx) == sysMap.end()) sysMap[idx] = s;
            }
        }

        // Constroi entradas para os 3 ramos
        std::vector<fastjet::PseudoJet> ch_def, ch_prl, vis_ak4;
        for (int i = 0; i < event.size(); ++i) {
            if (!event[i].isFinal()) continue;
            if (i == mu20[0] || i == mu20[1]) continue;
            fastjet::PseudoJet pj(event[i].px(), event[i].py(), event[i].pz(), event[i].e());
            pj.set_user_index(i);
            if (pass_z_def && !isNeutrino(event[i].id())) vis_ak4.push_back(pj);
            if (isChargedStable(event[i].id())) {
                if (pass_z_def) ch_def.push_back(pj);
                if (pass_z_prl && event[i].pT() > 0.5 && std::fabs(event[i].eta()) < 2.4) ch_prl.push_back(pj);
            }
        }

        // Ramo 1: default (R=0.5 charged, pT>=20, |eta|<2.0)
        if (pass_z_def) {
            std::vector<JetInfo> j_def;
            if (!ch_def.empty()) {
                fastjet::ClusterSequence cs(ch_def, jd_def);
                for (const auto& j : fastjet::sorted_by_pt(cs.inclusive_jets(20.0))) {
                    if (std::fabs(j.eta()) >= 2.0) continue;
                    JetInfo ji{j.pt(), j.eta(), j.phi(), j.px(), j.py(), {}};
                    for (const auto& c : j.constituents()) if (c.user_index() >= 0) ji.const_indices.push_back(c.user_index());
                    j_def.push_back(std::move(ji));
                }
            }
            recordBranchAndWrite(event, pZ, w, j_def, mpiPartons, nMpiEta2, maxPtMpiEta2, pt2MpiEta2, sysMap, sysMemo, cuts, acc_def, f_def);

            // Ramo 3: ak4_full (R=0.4 all visible, pT>=20, |eta|<2.0)
            std::vector<JetInfo> j_ak4;
            if (!vis_ak4.empty()) {
                fastjet::ClusterSequence cs(vis_ak4, jd_ak4);
                for (const auto& j : fastjet::sorted_by_pt(cs.inclusive_jets(20.0))) {
                    if (std::fabs(j.eta()) >= 2.0) continue;
                    JetInfo ji{j.pt(), j.eta(), j.phi(), j.px(), j.py(), {}};
                    for (const auto& c : j.constituents()) if (c.user_index() >= 0) ji.const_indices.push_back(c.user_index());
                    j_ak4.push_back(std::move(ji));
                }
            }
            recordBranchAndWrite(event, pZ, w, j_ak4, mpiPartons, nMpiEta2, maxPtMpiEta2, pt2MpiEta2, sysMap, sysMemo, cuts, acc_ak4, f_ak4);
        }

        // Ramo 2: common_prl (R=0.4 charged pT>0.5 |eta|<2.4 + area_sub 4-vetorial, pT>=20 |y|<2.0)
        if (pass_z_prl) {
            std::vector<JetInfo> j_prl;
            if (!ch_prl.empty()) {
                fastjet::ClusterSequenceArea cs_area(ch_prl, jd_ak4, area_def);
                bge.set_particles(ch_prl);
                std::vector<fastjet::PseudoJet> raw_j = cs_area.inclusive_jets(15.0);
                std::vector<fastjet::PseudoJet> sub_j = fastjet::sorted_by_pt(sub(raw_j));
                for (const auto& j : sub_j) {
                    if (j.pt() < 20.0 || std::fabs(j.rap()) >= 2.0) continue;
                    JetInfo ji{j.pt(), j.eta(), j.phi(), j.px(), j.py(), {}};
                    for (const auto& c : j.constituents()) {
                        if (c.user_index() >= 0) ji.const_indices.push_back(c.user_index());
                    }
                    j_prl.push_back(std::move(ji));
                }
            }
            recordBranchAndWrite(event, pZ, w, j_prl, mpiPartons, nMpiEta2, maxPtMpiEta2, pt2MpiEta2, sysMap, sysMemo, cuts, acc_prl, f_prl);
        }
    }

    f_def.close(); f_prl.close(); f_ak4.close();
    pythia.stat();

    std::ofstream js(outPrefix + ".truth.json");
    js << std::setprecision(10) << "{\n"
       << "  \"generator\": \"POWHEG_MiNNLO_Zj_Pythia8_Truth_v2\",\n"
       << "  \"tune\": \"CP5\",\n"
       << "  \"truth_format\": \"v2_22col_partonSystems\",\n"
       << "  \"seed\": " << seed << ",\n"
       << "  \"n_events\": " << nEvents << ",\n"
       << "  \"n_failed\": " << nFailed << ",\n"
       << "  \"n_spikes\": " << nSpikes << ",\n"
       << "  \"sigma_gen_mb\": " << pythia.info.sigmaGen() << ",\n";
    writeJsonBranch(js, cutNames, acc_def, "  ");
    js << ",\n  \"branches\": {\n    \"default\": {\n";
    writeJsonBranch(js, cutNames, acc_def, "      ");
    js << "\n    },\n    \"common_prl\": {\n";
    writeJsonBranch(js, cutNames, acc_prl, "      ");
    js << "\n    },\n    \"ak4_full\": {\n";
    writeJsonBranch(js, cutNames, acc_ak4, "      ");
    js << "\n    }\n  }\n}\n";

    std::cout << "Resumo Truth v2: n_events=" << nEvents
              << " ge2j(def/prl/ak4)=" << acc_def.n_ge2j << "/" << acc_prl.n_ge2j << "/" << acc_ak4.n_ge2j
              << " n_spikes=" << nSpikes << "\n";
    return (nEvents > 0) ? 0 : 1;
}
