// =============================================================================
// shower_minnlo_cp5_truth.cc
//
// Le eventos LHE gerados pelo POWHEG-BOX MiNNLO (Zj -> mu+ mu- + jatos) e
// executa parton shower, hadronizacao e MPI com Pythia8 (Tune oficial CMS CP5 +
// PowhegHooks nFinal=-1, MPIveto=0), SEM comprimir o registro do evento
// (preserva status 21-23 e 31-34 para truth tagging exato de MPI).
//
// NAO escreve HepMC pesado: grava apenas:
//   - <out_prefix>.cat.txt   (eventos >= 2 jatos carregados, 12 colunas)
//   - <out_prefix>.truth.json (contadores ponderados de Z por corte de pT_Z)
//
// Selecao identica a ana_onoffmix_worker_v2.py:
//   Z     : exatamente 2 muons finais pT > 20, |eta| < 2.5, carga oposta, 60 <= m <= 120 GeV
//   jatos : anti-kt R=0.5 sobre carregadas estaveis (sem os 2 muons), pT >= 20, |eta| < 2.0
//
// Colunas de .cat.txt:
//   weight ptz njets frac1_dr frac2_dr frac1_gen frac2_gen n_mpi_eta2 max_pt_mpi dptrel ds dphijj
//
// Uso:
//   ./shower_minnlo_cp5_truth <lhe_file> <out_prefix> <seed> [max_events]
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

// Retorna: 1 = primario/SPS (status 21..29), 2 = MPI (status 31..39), 0 = indeterminado.
// Subida deterministica pela cadeia de maes: na fragmentacao de corda de Lund (status >= 80
// com intervalo [mother1, mother2]), escolhe o parton-mae mais proximo em dR em vez de
// percorrer toda a corda (evita contaminacao por partons soft de MPI conectados na mesma corda).
static int traceParticleOrigin(const Event& event, int idx, std::unordered_map<int, int>& memo) {
    auto it = memo.find(idx);
    if (it != memo.end()) return it->second;

    std::unordered_set<int> visited;
    int cur = idx;
    int origin = 0;

    for (int step = 0; step < 200; ++step) {
        if (cur <= 2 || cur >= event.size() || !visited.insert(cur).second) break;
        const auto& p = event[cur];
        const int st = std::abs(p.status());

        if (st >= 21 && st <= 29) {
            origin = 1;
            break;
        }
        if (st >= 31 && st <= 39) {
            origin = 2;
            break;
        }

        const int m1 = p.mother1();
        const int m2 = p.mother2();
        if (m1 <= 0 && m2 <= 0) break;

        int next_idx = -1;
        if (m1 > 0 && m2 > m1 && st >= 80) {
            // Intervalo de partons da corda/cluster [m1, m2]: escolhe o mais proximo em dR
            double best_dr_hard = 1e18;
            int best_hard = -1;
            double best_dr_any = 1e18;
            int best_any = -1;
            for (int m = m1; m <= m2 && m < event.size(); ++m) {
                const double dr = deltaR(p, event[m]);
                if (dr < best_dr_any) {
                    best_dr_any = dr;
                    best_any = m;
                }
                if (event[m].pT() > 0.5 && dr < best_dr_hard) {
                    best_dr_hard = dr;
                    best_hard = m;
                }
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

    memo[idx] = origin;
    return origin;
}

struct JetInfo {
    double pt, eta, phi, px, py;
    std::vector<int> const_indices;
};

int main(int argc, char* argv[]) {
    if (argc < 4 || argc > 5) {
        std::cerr << "Uso: " << argv[0]
                  << " <lhe_file> <out_prefix> <seed> [max_events]\n";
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

    // 1. Entrada LHE e logs enxutos
    pythia.readString("Beams:frameType = 4");
    pythia.readString("Beams:LHEF = " + lheFile);
    pythia.readString("Next:numberShowInfo = 0");
    pythia.readString("Next:numberShowProcess = 0");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("Next:numberCount = 5000");

    // 2. Tune oficial CMS CP5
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

    // 3. Matching oficial CMS PowhegHooks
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

    // 4. Shower, hadronizacao, MPI ON e seed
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
    double nz_w[5]  = {0, 0, 0, 0, 0}, nz_w2[5] = {0, 0, 0, 0, 0};
    long   nz_n[5]  = {0, 0, 0, 0, 0};
    double n0_w[5]  = {0, 0, 0, 0, 0}, n0_w2[5] = {0, 0, 0, 0, 0};
    double n1_w[5]  = {0, 0, 0, 0, 0}, n1_w2[5] = {0, 0, 0, 0, 0};

    const double MAX_ABS_WEIGHT = 1.0e7;
    long nEvents = 0;
    long nFailed = 0;
    long nSpikes = 0;
    long nWrittenGe2 = 0;

    std::ofstream cat(outPrefix + ".cat.txt");
    cat << std::setprecision(8)
        << "# weight ptz njets frac1_dr frac2_dr frac1_gen frac2_gen n_mpi_eta2 max_pt_mpi dptrel ds dphijj\n";

    fastjet::JetDefinition jd(fastjet::antikt_algorithm, 0.5);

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
        const double w2 = w * w;

        // ---- Z: exatamente 2 muons finais pT>20, |eta|<2.5, carga oposta, 60<=m<=120
        std::vector<int> mu;
        for (int i = 0; i < event.size(); ++i) {
            if (!event[i].isFinal() || event[i].idAbs() != 13) continue;
            if (event[i].pT() <= 20.0 || std::fabs(event[i].eta()) >= 2.5) continue;
            mu.push_back(i);
        }
        if (mu.size() != 2 || event[mu[0]].id() + event[mu[1]].id() != 0) continue;
        const Vec4 pZ = event[mu[0]].p() + event[mu[1]].p();
        const double m = pZ.mCalc();
        if (m < 60.0 || m > 120.0) continue;
        const double ptz = pZ.pT();

        // ---- jatos de carregados estaveis (sem os 2 muons do Z)
        std::vector<fastjet::PseudoJet> ch;
        for (int i = 0; i < event.size(); ++i) {
            if (!event[i].isFinal() || !isChargedStable(event[i].id())) continue;
            if (i == mu[0] || i == mu[1]) continue;
            fastjet::PseudoJet pj(event[i].px(), event[i].py(), event[i].pz(), event[i].e());
            pj.set_user_index(i);
            ch.push_back(pj);
        }

        std::vector<JetInfo> jets;
        if (!ch.empty()) {
            fastjet::ClusterSequence cs(ch, jd);
            std::vector<fastjet::PseudoJet> all = fastjet::sorted_by_pt(cs.inclusive_jets(20.0));
            for (const auto& j : all) {
                if (std::fabs(j.eta()) >= 2.0) continue;
                JetInfo ji{j.pt(), j.eta(), j.phi(), j.px(), j.py(), {}};
                for (const auto& c : j.constituents()) {
                    if (c.user_index() >= 0) ji.const_indices.push_back(c.user_index());
                }
                jets.push_back(std::move(ji));
            }
        }

        const int nj = static_cast<int>(jets.size());
        for (int c = 0; c < 5; ++c) {
            if (ptz < cuts[c]) {
                nz_w[c] += w;
                nz_w2[c] += w2;
                ++nz_n[c];
                if (nj == 0) { n0_w[c] += w; n0_w2[c] += w2; }
                if (nj == 1) { n1_w[c] += w; n1_w2[c] += w2; }
            }
        }
        if (nj < 2) continue;

        // ---- 1) Partons MPI (status 33/34) para metodo dR e veto estilo CMS W+2j
        std::vector<Vec4> mpiPartons;
        int nMpiEta2 = 0;
        double maxPtMpi = 0.0;
        for (int i = 0; i < event.size(); ++i) {
            const int st = std::abs(event[i].status());
            if ((st == 33 || st == 34) && event[i].isParton() && event[i].pT() > 1e-6) {
                mpiPartons.push_back(event[i].p());
                if (std::fabs(event[i].eta()) < 2.0) ++nMpiEta2;
                if (event[i].pT() > maxPtMpi) maxPtMpi = event[i].pT();
            }
        }

        double frac_dr[2] = {0.0, 0.0};
        for (int k = 0; k < 2; ++k) {
            double s = 0.0;
            for (const auto& p : mpiPartons) {
                const double dphi = std::fabs(std::remainder(jets[k].phi - p.phi(), 2.0 * M_PI));
                const double deta = jets[k].eta - p.eta();
                if (std::sqrt(dphi * dphi + deta * deta) < 0.5) s += p.pT();
            }
            frac_dr[k] = (jets[k].pt > 0.0) ? (s / jets[k].pt) : 0.0;
        }

        // ---- 2) Genealogia exata por constituinte ate status 21-29 (SPS) / 31-39 (MPI)
        std::unordered_map<int, int> originMemo;
        double frac_gen[2] = {0.0, 0.0};
        for (int k = 0; k < 2; ++k) {
            double sum_pt = 0.0;
            double mpi_pt = 0.0;
            for (int idx : jets[k].const_indices) {
                const double cpt = event[idx].pT();
                sum_pt += cpt;
                if (traceParticleOrigin(event, idx, originMemo) == 2) mpi_pt += cpt;
            }
            frac_gen[k] = (sum_pt > 0.0) ? (mpi_pt / sum_pt) : 0.0;
        }

        const double sx = jets[0].px + jets[1].px;
        const double sy = jets[0].py + jets[1].py;
        const double ptjj = std::sqrt(sx * sx + sy * sy);
        const double dptrel = ptjj / (jets[0].pt + jets[1].pt);
        const double dphijj = std::fabs(std::remainder(jets[0].phi - jets[1].phi, 2.0 * M_PI));
        double ds = -1.0;
        if (ptz * ptjj > 1e-9) {
            const double cosd = (pZ.px() * sx + pZ.py() * sy) / (ptz * ptjj);
            ds = std::acos(std::max(-1.0, std::min(1.0, cosd)));
        }

        cat << w << " " << ptz << " " << nj << " "
            << frac_dr[0] << " " << frac_dr[1] << " "
            << frac_gen[0] << " " << frac_gen[1] << " "
            << nMpiEta2 << " " << maxPtMpi << " "
            << dptrel << " " << ds << " " << dphijj << "\n";
        ++nWrittenGe2;
    }
    cat.close();
    pythia.stat();

    std::ofstream js(outPrefix + ".truth.json");
    js << std::setprecision(10) << "{\n"
       << "  \"generator\": \"POWHEG_MiNNLO_Zj_Pythia8_Truth\",\n"
       << "  \"tune\": \"CP5\",\n"
       << "  \"seed\": " << seed << ",\n"
       << "  \"n_events\": " << nEvents << ",\n"
       << "  \"n_failed\": " << nFailed << ",\n"
       << "  \"n_spikes\": " << nSpikes << ",\n"
       << "  \"n_ge2j\": " << nWrittenGe2 << ",\n"
       << "  \"sigma_gen_mb\": " << pythia.info.sigmaGen() << ",\n"
       << "  \"cuts\": [";
    for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << "\"" << cutNames[c] << "\"";
    js << "],\n  \"nz_w\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << nz_w[c];
    js << "],\n  \"nz_w2\": ["; for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << nz_w2[c];
    js << "],\n  \"nz_n\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << nz_n[c];
    js << "],\n  \"n0_w\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << n0_w[c];
    js << "],\n  \"n0_w2\": ["; for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << n0_w2[c];
    js << "],\n  \"n1_w\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << n1_w[c];
    js << "],\n  \"n1_w2\": ["; for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << n1_w2[c];
    js << "]\n}\n";

    std::cout << "Resumo Truth: n_events=" << nEvents << " n_ge2j=" << nWrittenGe2
              << " n_spikes=" << nSpikes << "\n";
    return (nEvents > 0) ? 0 : 1;
}
