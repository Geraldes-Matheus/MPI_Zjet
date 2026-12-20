// =============================================================================
// shower_minnlo_cp5_hepmc.cc
//
// Le eventos LHE gerados pelo POWHEG-BOX MiNNLO (Zj -> mu+ mu- + jatos) e
// executa parton shower, hadronizacao e MPI com Pythia8 usando:
//   - Tune oficial CMS CP5 (PythiaCP5Settings_cfi.py)
//   - Matching oficial CMS PowhegHooks (Pythia8PowhegEmissionVetoSettings_cfi.py)
//     com POWHEG:nFinal = -1 (recomendado para MiNNLO) e POWHEG:MPIveto = 0
//   - Saida comprimida em .hepmc.gz (apenas particulas finais isFinal(), zlib)
//   - Sidecar .hepmc.gz.xsec.json com metadados, pesos e fracao de pesos negativos
//
// Uso:
//   ./shower_minnlo_cp5_hepmc <lhe_file> <mpi:on|off> <output.hepmc.gz> <seed> [max_events]
// =============================================================================

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"
#include "Pythia8Plugins/PowhegHooks.h"

#include <zlib.h>

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace Pythia8;

class GzipWriter {
public:
    explicit GzipWriter(const std::string& path)
        : gz_(gzopen(path.c_str(), "wb9")) {
        if (!gz_) {
            throw std::runtime_error("GzipWriter: nao abriu " + path);
        }
    }

    ~GzipWriter() {
        if (gz_) gzclose(gz_);
    }

    GzipWriter(const GzipWriter&) = delete;
    GzipWriter& operator=(const GzipWriter&) = delete;

    void flush_stream(std::ostringstream& ss) {
        const std::string& s = ss.str();
        if (s.empty()) return;
        if (gzwrite(gz_, s.data(), static_cast<unsigned>(s.size())) == 0) {
            throw std::runtime_error("GzipWriter: gzwrite falhou");
        }
        ss.str("");
        ss.clear();
    }

private:
    gzFile gz_;
};

int main(int argc, char* argv[]) {
    if (argc < 5 || argc > 6) {
        std::cerr << "Uso: " << argv[0]
                  << " <lhe_file> <mpi:on|off> <output.hepmc.gz> <seed> [max_events]\n";
        return 1;
    }

    const std::string lheFile    = argv[1];
    const std::string mpiStatus  = argv[2];
    const std::string outputFile = argv[3];
    const long seed              = std::atol(argv[4]);
    const long maxEvents         = (argc == 6) ? std::atol(argv[5]) : -1;

    if (mpiStatus != "on" && mpiStatus != "off") {
        std::cerr << "ERRO: <mpi> deve ser 'on' ou 'off', recebido: " << mpiStatus << "\n";
        return 1;
    }
    if (seed < 1 || seed > 900000000) {
        std::cerr << "ERRO: <seed> fora do intervalo valido (1..900000000): " << seed << "\n";
        return 1;
    }

    std::cout << "========== MiNNLO + Pythia8 CMS CP5 ==========\n";
    std::cout << "Pythia8 version : " << PYTHIA_VERSION_INTEGER << "\n";
    std::cout << "LHE input       : " << lheFile << "\n";
    std::cout << "MPI             : " << mpiStatus << "\n";
    std::cout << "Output          : " << outputFile << "\n";
    std::cout << "Seed            : " << seed << "\n";
    if (maxEvents > 0) std::cout << "Max events      : " << maxEvents << "\n";

    Pythia pythia;
    Event& event = pythia.event;

    // 1. Entrada LHE (POWHEG MiNNLO) e logs enxutos para producao em lote
    pythia.readString("Beams:frameType = 4");
    pythia.readString("Beams:LHEF = " + lheFile);
    pythia.readString("Next:numberShowInfo = 0");
    pythia.readString("Next:numberShowProcess = 0");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("Next:numberCount = 5000");

    // 2. Tune oficial CMS CP5 (PythiaCP5Settings_cfi.py)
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

    // 3. Matching oficial CMS PowhegHooks (Pythia8PowhegEmissionVetoSettings_cfi.py)
    //    POWHEG:nFinal = -1 (padrao Pythia >= 8.309 e recomendado CMS para MiNNLO)
    //    POWHEG:MPIveto = 0 (nao veta MPI acima de SCALUP, preservando DPS/MPI em pTZ baixo)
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

    // 4. Shower, hadronizacao, MPI e seed
    pythia.readString("PartonLevel:ISR = on");
    pythia.readString("PartonLevel:FSR = on");
    pythia.readString("HadronLevel:Hadronize = on");
    pythia.readString("PartonLevel:MPI = " + mpiStatus);
    pythia.readString("Random:setSeed = on");
    pythia.readString("Random:seed = " + std::to_string(seed));

    if (!pythia.init()) {
        std::cerr << "ERRO: Pythia8 falhou ao inicializar!\n";
        return 1;
    }

    HepMC::Pythia8ToHepMC toHepMC;
    std::ostringstream buf;
    HepMC::IO_GenEvent hepmc_io(buf);
    GzipWriter gz(outputFile);

    long nWritten         = 0;
    long nFailed          = 0;
    long nSkippedNoDimuon = 0;
    long nNegWeight       = 0;
    double sumW           = 0.0;
    double sumW2          = 0.0;

    while (true) {
        if (maxEvents > 0 && nWritten >= maxEvents) break;
        if (!pythia.next()) {
            if (pythia.info.atEndOfFile()) break;
            ++nFailed;
            if (nFailed > 200) {
                std::cerr << "ERRO: mais de 200 falhas consecutivas/totais no Pythia8.\n";
                break;
            }
            continue;
        }

        // Verifica presenca de mu- e mu+ finais (canal Z -> mu+ mu-)
        bool hasMuon = false, hasMuonBar = false;
        for (int i = 0; i < event.size(); ++i) {
            if (!event[i].isFinal()) continue;
            if (event[i].id() ==  13) hasMuon    = true;
            if (event[i].id() == -13) hasMuonBar = true;
        }
        if (!hasMuon || !hasMuonBar) {
            ++nSkippedNoDimuon;
            continue;
        }

        // Comprime o registro do evento para apenas particulas finais (padrao main135)
        int sizeOld = event.size();
        int sizeNew = 3;
        for (int i = 3; i < sizeOld; ++i) {
            if (event[i].isFinal()) {
                event[sizeNew] = event[i];
                event[sizeNew].mothers(1, 2);
                ++sizeNew;
            }
        }
        event.popBack(sizeOld - sizeNew);
        event[1].daughters(3, sizeNew - 1);
        event[2].daughters(3, sizeNew - 1);

        const double w = pythia.info.weight();
        sumW  += w;
        sumW2 += w * w;
        if (w < 0.0) ++nNegWeight;

        HepMC::GenEvent* hepmcEvent = new HepMC::GenEvent();
        toHepMC.fill_next_event(pythia, hepmcEvent);
        hepmc_io << hepmcEvent;
        delete hepmcEvent;

        gz.flush_stream(buf);
        ++nWritten;
    }

    pythia.stat();

    const double sigmaGenMb = pythia.info.sigmaGen();
    const double fracNeg = (nWritten > 0) ? (static_cast<double>(nNegWeight) / nWritten) : 0.0;

    std::ofstream meta(outputFile + ".xsec.json");
    meta << std::setprecision(10)
         << "{\n"
         << "  \"generator\": \"POWHEG_MiNNLO_Zj_Pythia8\",\n"
         << "  \"pythia_version\": " << PYTHIA_VERSION_INTEGER << ",\n"
         << "  \"tune\": \"CP5\",\n"
         << "  \"pdf\": \"NNPDF31_nnlo_as_0118\",\n"
         << "  \"powheg_hooks\": true,\n"
         << "  \"nFinal\": -1,\n"
         << "  \"MPIveto\": 0,\n"
         << "  \"mpi\": \"" << mpiStatus << "\",\n"
         << "  \"seed\": " << seed << ",\n"
         << "  \"n_written\": " << nWritten << ",\n"
         << "  \"n_failed\": " << nFailed << ",\n"
         << "  \"n_skipped_no_dimuon\": " << nSkippedNoDimuon << ",\n"
         << "  \"n_neg_weight\": " << nNegWeight << ",\n"
         << "  \"frac_neg_weight\": " << fracNeg << ",\n"
         << "  \"sum_w\": " << sumW << ",\n"
         << "  \"sum_w2\": " << sumW2 << ",\n"
         << "  \"sigma_gen_mb\": " << sigmaGenMb << "\n"
         << "}\n";

    std::cout << "Resumo: n_written=" << nWritten
              << " n_neg=" << nNegWeight << " (" << (100.0 * fracNeg) << "%)"
              << " sigma_gen_mb=" << sigmaGenMb << "\n";

    return (nWritten > 0) ? 0 : 1;
}
