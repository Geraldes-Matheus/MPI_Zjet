// =============================================================================
// gen_j_hardqcd_cp5.cc — HardQCD:all (2->2) em Pythia8 com Tune oficial CMS CP5
//
// Gera eventos QCD 2->2 em UM bin de pTHat por execucao, usando exatamente o
// mesmo tune CMS CP5 e PDF (LHAPDF6:NNPDF31_nnlo_as_0118) da campanha MiNNLO:
//   * MPI "off": um unico espalhamento duro (+ ISR/FSR) -> Event Mixing e
//                sigma_jet(pT > pTj,min) da Eq. (5) do PRL.
//   * MPI "on" : opcional, para cross-check inclusivo.
//
// Uso:
//   ./gen_j_hardqcd_cp5 <on|off> <output.hepmc.gz> <seed> <nEvents> <pTHatMin> <pTHatMax>
//   Se pTHatMax <= pTHatMin, PhaseSpace:pTHatMax = -1 (sem limite superior).
//
// Saida extra: <output>.xsec.json escrito APOS fechar o .gz.
// =============================================================================

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"

#include <zlib.h>

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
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
    if (argc != 7) {
        std::cerr << "Uso: " << argv[0]
                  << " <on|off> <output.hepmc.gz> <seed> <nEvents>"
                     " <pTHatMin> <pTHatMax>\n";
        return 1;
    }

    const std::string mpiStatus  = argv[1];
    const std::string outputName = argv[2];
    const long   seed            = std::atol(argv[3]);
    const int    nEvents         = std::atoi(argv[4]);
    const double pTHatMin        = std::atof(argv[5]);
    double       pTHatMax        = std::atof(argv[6]);

    if (mpiStatus != "on" && mpiStatus != "off") {
        std::cerr << "ERRO: <mpi> deve ser 'on' ou 'off', recebido: " << mpiStatus << "\n";
        return 1;
    }
    if (seed < 1 || seed > 900000000) {
        std::cerr << "ERRO: seed fora do intervalo valido (1..900000000): " << seed << "\n";
        return 1;
    }
    if (nEvents <= 0) {
        std::cerr << "ERRO: nEvents deve ser > 0\n";
        return 1;
    }
    if (pTHatMin <= 0.) {
        std::cerr << "ERRO: pTHatMin deve ser > 0\n";
        return 1;
    }
    if (pTHatMax <= pTHatMin) pTHatMax = -1.;   // ultimo bin sem limite superior

    std::cout << "========== Pythia8 HardQCD CMS CP5 ==========\n";
    std::cout << "Pythia8 version : " << PYTHIA_VERSION_INTEGER << "\n";
    std::cout << "MPI             : " << mpiStatus << "\n";
    std::cout << "pTHat           : [" << pTHatMin << ", " << pTHatMax << "] GeV\n";
    std::cout << "nEvents         : " << nEvents << "\n";
    std::cout << "Seed            : " << seed << "\n";
    std::cout << "Output          : " << outputName << "\n";

    Pythia pythia;
    Event& event = pythia.event;

    // 1. Feixes e logs enxutos
    pythia.readString("Beams:idA = 2212");
    pythia.readString("Beams:idB = 2212");
    pythia.readString("Beams:eCM = 13000.");
    pythia.readString("Next:numberShowInfo = 0");
    pythia.readString("Next:numberShowProcess = 0");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("Next:numberCount = 10000");

    // 2. Processo HardQCD 2->2 no bin de pTHat
    pythia.readString("HardQCD:all = on");
    pythia.readString("PhaseSpace:pTHatMin = " + std::to_string(pTHatMin));
    pythia.readString("PhaseSpace:pTHatMax = " + std::to_string(pTHatMax));

    // 3. Tune oficial CMS CP5 (identico ao shower_minnlo_cp5_hepmc.cc)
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

    // 4. Shower, hadronizacao, MPI e seed
    pythia.readString("PartonLevel:ISR = on");
    pythia.readString("PartonLevel:FSR = on");
    pythia.readString("HadronLevel:Hadronize = on");
    pythia.readString("PartonLevel:MPI = " + mpiStatus);
    pythia.readString("Random:setSeed = on");
    pythia.readString("Random:seed = " + std::to_string(seed));

    if (!pythia.init()) {
        std::cerr << "ERRO: Pythia8 nao inicializou!\n";
        return 1;
    }

    int nGenerated = 0;
    int nFailed    = 0;

    {   // Escopo garante fechamento de .gz antes de gravar o .xsec.json
        HepMC::Pythia8ToHepMC toHepMC;
        std::ostringstream buf;
        HepMC::IO_GenEvent hepmc_io(buf);
        GzipWriter gz(outputName);

        for (int iEvent = 0; iEvent < nEvents; ++iEvent) {
            if (!pythia.next()) {
                ++nFailed;
                continue;
            }

            // Compressao: apenas particulas finais (status 1), padrao main135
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

            HepMC::GenEvent* hepmcEvent = new HepMC::GenEvent();
            toHepMC.fill_next_event(pythia, hepmcEvent);
            hepmc_io << hepmcEvent;
            delete hepmcEvent;

            gz.flush_stream(buf);
            ++nGenerated;
        }
    }

    pythia.stat();

    std::ofstream xs(outputName + ".xsec.json");
    xs << std::setprecision(12)
       << "{\n"
       << "  \"generator\": \"Pythia8_HardQCD_CP5\",\n"
       << "  \"pythia_version\": " << PYTHIA_VERSION_INTEGER << ",\n"
       << "  \"tune\": \"CP5\",\n"
       << "  \"pdf\": \"NNPDF31_nnlo_as_0118\",\n"
       << "  \"sigma_gen_mb\": " << pythia.info.sigmaGen() << ",\n"
       << "  \"sigma_err_mb\": " << pythia.info.sigmaErr() << ",\n"
       << "  \"n_accepted\": " << pythia.info.nAccepted() << ",\n"
       << "  \"n_written\": " << nGenerated << ",\n"
       << "  \"n_failed\": " << nFailed << ",\n"
       << "  \"pthat_min\": " << pTHatMin << ",\n"
       << "  \"pthat_max\": " << pTHatMax << ",\n"
       << "  \"mpi\": \"" << mpiStatus << "\",\n"
       << "  \"seed\": " << seed << "\n"
       << "}\n";
    xs.close();

    std::cout << "Resumo HardQCD CP5 (pTHat " << pTHatMin << "-" << pTHatMax
              << ", MPI " << mpiStatus << "): " << nGenerated
              << " escritos, " << nFailed << " falhas, sigma_gen = "
              << pythia.info.sigmaGen() << " mb\n";

    return (nGenerated > 0) ? 0 : 1;
}
