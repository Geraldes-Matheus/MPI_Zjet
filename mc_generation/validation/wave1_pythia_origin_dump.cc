// =============================================================================
// wave1_pythia_origin_dump.cc
//
// Diagnostico rapido da Onda 1 (10-100 eventos) para auditar os 3 defeitos de
// traceParticleOrigin() em shower_minnlo_cp5_truth.cc e testar a API Pythia8
// em CMSSW_13_3_3 (partonSystems, motherList, allowRescatter), comparando:
//   - origin atual {0, 1, 2} vs partonSystems iSys {0=primario, >=1=MPI}
//   - causas de origin==0 (MPI-ISR status 43 / 51->43, feixe, truncamento st 71..79)
//   - eventos Z+>=2j: cat_curr vs cat_sys e separacao same-MPI vs diff-MPI em cat==2
//
// Compilacao:
//   LINK_FASTJET=1 bash mc_generation/pythia8/scripts/compile_shower_minnlo_cp5.sh \
//     mc_generation/validation/wave1_pythia_origin_dump.cc \
//     mc_generation/validation/wave1_pythia_origin_dump
//
// Uso:
//   ./wave1_pythia_origin_dump <lhe_file> [out_json] [seed] [max_events]
//   ./wave1_pythia_origin_dump <lhe_file> <out_json> --nev 100
// =============================================================================

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/PowhegHooks.h"
#include "fastjet/ClusterSequence.hh"
#include "fastjet/PseudoJet.hh"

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

static double deltaR(const Particle& a, const Particle& b) {
    const double dphi = std::fabs(std::remainder(a.phi() - b.phi(), 2.0 * M_PI));
    const double deta = a.eta() - b.eta();
    return std::sqrt(dphi * dphi + deta * deta);
}

// Implementacao atual de traceParticleOrigin() + diagnostico de causa-raiz para origin==0
static int traceOriginCurrent(const Event& event, int idx, std::string& zero_cause) {
    std::unordered_set<int> visited;
    int cur = idx;
    bool saw_st43 = false;
    bool saw_st71_79_range = false;
    bool saw_beam = false;

    for (int step = 0; step < 200; ++step) {
        if (cur <= 2 || cur >= event.size() || !visited.insert(cur).second) {
            if (cur <= 2) saw_beam = true;
            break;
        }
        const auto& p = event[cur];
        const int st = std::abs(p.status());
        if (st >= 21 && st <= 29) return 1;
        if (st >= 31 && st <= 39) return 2;
        if (st == 43) saw_st43 = true;

        const int m1 = p.mother1();
        const int m2 = p.mother2();
        if (m1 <= 0 && m2 <= 0) {
            saw_beam = true;
            break;
        }
        if (m1 > 0 && m2 > m1 && st >= 71 && st <= 79) saw_st71_79_range = true;

        int next_idx = -1;
        if (m1 > 0 && m2 > m1 && st >= 80) {
            double best_dr_hard = 1e18, best_dr_any = 1e18;
            int best_hard = -1, best_any = -1;
            for (int m = m1; m <= m2 && m < event.size(); ++m) {
                const double dr = deltaR(p, event[m]);
                if (dr < best_dr_any) { best_dr_any = dr; best_any = m; }
                if (event[m].pT() > 0.5 && dr < best_dr_hard) { best_dr_hard = dr; best_hard = m; }
            }
            next_idx = (best_hard > 0) ? best_hard : best_any;
        } else if (m1 > 0 && m2 > 0 && m2 != m1 && m1 < event.size() && m2 < event.size()) {
            next_idx = (deltaR(p, event[m1]) <= deltaR(p, event[m2])) ? m1 : m2;
        } else {
            next_idx = (m1 > 0) ? m1 : m2;
        }
        if (next_idx <= 0 || next_idx >= event.size()) break;
        cur = next_idx;
    }

    if (saw_st43) zero_cause = "mpi_isr_st43";
    else if (saw_st71_79_range) zero_cause = "trunc_st71_79";
    else if (saw_beam) zero_cause = "beam_remnant";
    else zero_cause = "other_origin0";
    return 0;
}

// Rastreamento via partonSystems + motherList() (retorna iSys >= 0 ou -1 se indeterminado)
static int traceOriginPartonSys(const Event& event, int idx, const std::unordered_map<int, int>& sysMap) {
    std::unordered_set<int> visited;
    int cur = idx;
    for (int step = 0; step < 200; ++step) {
        if (cur <= 2 || cur >= event.size() || !visited.insert(cur).second) break;
        auto it = sysMap.find(cur);
        if (it != sysMap.end()) return it->second;

        const auto& p = event[cur];
        const int st = std::abs(p.status());
        std::vector<int> moms = event[cur].motherList();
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
    return -1;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Uso: " << argv[0] << " <lhe_file> [out_json] [seed] [max_events]\n";
        return 1;
    }

    std::string lheFile = argv[1];
    std::string outJson = (argc >= 3 && std::string(argv[2]).rfind("--", 0) != 0)
                            ? argv[2]
                            : "wave1_pythia_origin_dump_report.json";
    long seed = 405000;
    long maxEvents = 100;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--nev" && i + 1 < argc) { maxEvents = std::atol(argv[++i]); }
        else if (i == 3 && a.rfind("--", 0) != 0) { seed = std::atol(a.c_str()); }
        else if (i == 4 && a.rfind("--", 0) != 0) { maxEvents = std::atol(a.c_str()); }
    }

    Pythia pythia;
    Event& event = pythia.event;

    pythia.readString("Beams:frameType = 4");
    pythia.readString("Beams:LHEF = " + lheFile);
    pythia.readString("Next:numberShowInfo = 0");
    pythia.readString("Next:numberShowProcess = 0");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("Next:numberCount = 50");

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

    const bool allowRescatter = pythia.settings.flag("MultipartonInteractions:allowRescatter");
    fastjet::JetDefinition jd(fastjet::antikt_algorithm, 0.5);

    long nEvents = 0, nZ = 0, nGe2j = 0;
    long nConstTot = 0;
    double ptConstTot = 0.0;
    std::map<int, long> origCurrCount, origSysCount;
    std::map<int, double> origCurrPt, origSysPt;
    std::map<std::string, long> zeroCauseCount;
    std::map<std::string, double> zeroCausePt;

    long cm_cat[3][3] = {{0}};
    double cm_cat_w[3][3] = {{0.0}};
    long nCat2Curr_sameMPI = 0, nCat2Curr_diffMPI = 0, nCat2Curr_ambig = 0;
    long nCat2Sys_sameMPI = 0, nCat2Sys_diffMPI = 0;

    while (nEvents < maxEvents && pythia.next()) {
        ++nEvents;
        const double w = pythia.info.weight();

        std::vector<int> mu;
        for (int i = 0; i < event.size(); ++i) {
            if (event[i].isFinal() && event[i].idAbs() == 13 && event[i].pT() > 20.0 && std::fabs(event[i].eta()) < 2.5)
                mu.push_back(i);
        }
        if (mu.size() != 2 || event[mu[0]].id() + event[mu[1]].id() != 0) continue;
        const Vec4 pZ = event[mu[0]].p() + event[mu[1]].p();
        if (pZ.mCalc() < 60.0 || pZ.mCalc() > 120.0) continue;
        ++nZ;

        std::vector<fastjet::PseudoJet> ch;
        for (int i = 0; i < event.size(); ++i) {
            if (!event[i].isFinal() || !isChargedStable(event[i].id())) continue;
            if (i == mu[0] || i == mu[1]) continue;
            fastjet::PseudoJet pj(event[i].px(), event[i].py(), event[i].pz(), event[i].e());
            pj.set_user_index(i);
            ch.push_back(pj);
        }
        if (ch.empty()) continue;

        fastjet::ClusterSequence cs(ch, jd);
        std::vector<fastjet::PseudoJet> all = fastjet::sorted_by_pt(cs.inclusive_jets(20.0));
        std::vector<fastjet::PseudoJet> jets;
        for (const auto& j : all) {
            if (std::fabs(j.eta()) < 2.0) jets.push_back(j);
        }
        if (jets.size() < 2) continue;
        ++nGe2j;

        // Mapa partonSystems -> iSys
        std::unordered_map<int, int> sysMap;
        const int nSys = pythia.partonSystems.sizeSys();
        for (int s = 0; s < nSys; ++s) {
            const int sz = pythia.partonSystems.sizeAll(s);
            for (int k = 0; k < sz; ++k) {
                const int idx = pythia.partonSystems.getAll(s, k);
                if (idx > 0 && sysMap.find(idx) == sysMap.end()) sysMap[idx] = s;
            }
        }

        int j_cat_curr[2] = {0, 0};
        int j_cat_sys[2] = {0, 0};
        int j_dom_sys[2] = {-1, -1};

        for (size_t k = 0; k < jets.size(); ++k) {
            double sum_pt = 0.0, pt_mpi_curr = 0.0, pt_mpi_sys = 0.0;
            std::map<int, double> pt_by_sys;
            for (const auto& c : jets[k].constituents()) {
                const int idx = c.user_index();
                if (idx < 0) continue;
                const double cpt = event[idx].pT();
                sum_pt += cpt;

                std::string cause;
                const int oc = traceOriginCurrent(event, idx, cause);
                const int osys = traceOriginPartonSys(event, idx, sysMap);
                const int sys_cls = (osys < 0) ? 0 : ((osys == 0) ? 1 : 2);

                ++nConstTot;
                ptConstTot += cpt;
                ++origCurrCount[oc];
                origCurrPt[oc] += cpt;
                ++origSysCount[sys_cls];
                origSysPt[sys_cls] += cpt;
                if (oc == 0) {
                    ++zeroCauseCount[cause];
                    zeroCausePt[cause] += cpt;
                }
                if (oc == 2) pt_mpi_curr += cpt;
                if (sys_cls == 2) pt_mpi_sys += cpt;
                if (osys >= 0) pt_by_sys[osys] += cpt;
            }
            if (k < 2 && sum_pt > 0.0) {
                j_cat_curr[k] = (pt_mpi_curr / sum_pt > 0.5) ? 1 : 0;
                j_cat_sys[k] = (pt_mpi_sys / sum_pt > 0.5) ? 1 : 0;
                int best_s = -1;
                double best_p = -1.0;
                for (const auto& kv : pt_by_sys) {
                    if (kv.second > best_p) { best_p = kv.second; best_s = kv.first; }
                }
                j_dom_sys[k] = best_s;
            }
        }

        const int cat_c = j_cat_curr[0] + j_cat_curr[1];
        const int cat_s = j_cat_sys[0] + j_cat_sys[1];
        ++cm_cat[cat_c][cat_s];
        cm_cat_w[cat_c][cat_s] += w;

        if (cat_c == 2) {
            if (j_dom_sys[0] >= 1 && j_dom_sys[1] >= 1) {
                if (j_dom_sys[0] == j_dom_sys[1]) ++nCat2Curr_sameMPI;
                else ++nCat2Curr_diffMPI;
            } else {
                ++nCat2Curr_ambig;
            }
        }
        if (cat_s == 2) {
            if (j_dom_sys[0] >= 1 && j_dom_sys[1] >= 1 && j_dom_sys[0] == j_dom_sys[1]) ++nCat2Sys_sameMPI;
            else ++nCat2Sys_diffMPI;
        }
    }

    auto fracCount = [&](long c) { return nConstTot > 0 ? static_cast<double>(c) / nConstTot : 0.0; };
    auto fracPt = [&](double p) { return ptConstTot > 0.0 ? p / ptConstTot : 0.0; };

    std::ofstream out(outJson);
    out << std::setprecision(8) << "{\n"
        << "  \"n_events\": " << nEvents << ",\n"
        << "  \"n_Z\": " << nZ << ",\n"
        << "  \"n_ge2j\": " << nGe2j << ",\n"
        << "  \"pythia_api\": {\n"
        << "    \"partonSystems_available\": true,\n"
        << "    \"motherList_available\": true,\n"
        << "    \"allowRescatter_CP5\": " << (allowRescatter ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"constituents\": {\n"
        << "    \"n_total\": " << nConstTot << ",\n"
        << "    \"pt_total\": " << ptConstTot << ",\n"
        << "    \"curr_origin_0_count_frac\": " << fracCount(origCurrCount[0]) << ",\n"
        << "    \"curr_origin_0_pt_frac\": " << fracPt(origCurrPt[0]) << ",\n"
        << "    \"curr_origin_1_pt_frac\": " << fracPt(origCurrPt[1]) << ",\n"
        << "    \"curr_origin_2_pt_frac\": " << fracPt(origCurrPt[2]) << ",\n"
        << "    \"sys_unknown_pt_frac\": " << fracPt(origSysPt[0]) << ",\n"
        << "    \"sys_primary_pt_frac\": " << fracPt(origSysPt[1]) << ",\n"
        << "    \"sys_mpi_pt_frac\": " << fracPt(origSysPt[2]) << ",\n"
        << "    \"origin0_causes_pt_frac\": {\n"
        << "      \"mpi_isr_st43\": " << fracPt(zeroCausePt["mpi_isr_st43"]) << ",\n"
        << "      \"trunc_st71_79\": " << fracPt(zeroCausePt["trunc_st71_79"]) << ",\n"
        << "      \"beam_remnant\": " << fracPt(zeroCausePt["beam_remnant"]) << ",\n"
        << "      \"other_origin0\": " << fracPt(zeroCausePt["other_origin0"]) << "\n"
        << "    }\n"
        << "  },\n"
        << "  \"events_ge2j\": {\n"
        << "    \"confusion_cat_curr_vs_sys\": [\n"
        << "      [" << cm_cat[0][0] << ", " << cm_cat[0][1] << ", " << cm_cat[0][2] << "],\n"
        << "      [" << cm_cat[1][0] << ", " << cm_cat[1][1] << ", " << cm_cat[1][2] << "],\n"
        << "      [" << cm_cat[2][0] << ", " << cm_cat[2][1] << ", " << cm_cat[2][2] << "]\n"
        << "    ],\n"
        << "    \"cat2_curr_sameMPI\": " << nCat2Curr_sameMPI << ",\n"
        << "    \"cat2_curr_diffMPI\": " << nCat2Curr_diffMPI << ",\n"
        << "    \"cat2_curr_ambig\": " << nCat2Curr_ambig << ",\n"
        << "    \"cat2_sys_sameMPI\": " << nCat2Sys_sameMPI << ",\n"
        << "    \"cat2_sys_diffMPI\": " << nCat2Sys_diffMPI << "\n"
        << "  }\n"
        << "}\n";

    std::cout << "=== wave1_pythia_origin_dump ===\n"
              << "Events=" << nEvents << " Z=" << nZ << " >=2j=" << nGe2j
              << " | origin==0 pT frac=" << fracPt(origCurrPt[0])
              << " (mpi_isr_st43=" << fracPt(zeroCausePt["mpi_isr_st43"]) << ")\n"
              << "Relatorio salvo em: " << outJson << "\n";
    return 0;
}
