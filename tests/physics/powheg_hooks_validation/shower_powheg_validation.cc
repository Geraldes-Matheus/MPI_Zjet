// =============================================================================
// shower_powheg_validation.cc
// Harness isolado para validar POWHEG+Pythia8 com e sem PowhegHooks.h
// ANTES de alterar o codigo de producao.
//
// Uso:
//   ./shower_powheg_validation <lhe_file> <mpi:on|off> <hooks:on|off>
//                              <nfinal:1|2> <mpiveto:0|1>
//                              <output.hepmc.gz> <seed> [max_events]
// =============================================================================

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"
#include "Pythia8Plugins/PowhegHooks.h"

#include <zlib.h>

#include <cstdlib>
#include <fstream>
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
    if (argc < 8 || argc > 9) {
        std::cerr << "Uso: " << argv[0]
                  << " <lhe_file> <mpi:on|off> <hooks:on|off> <nfinal:1|2> <mpiveto:0|1>"
                     " <output.hepmc.gz> <seed> [max_events]\n";
        return 1;
    }

    const std::string lheFile    = argv[1];
    const std::string mpiStatus  = argv[2];
    const std::string hooksMode  = argv[3];
    const int nFinal             = std::atoi(argv[4]);
    const int mpiVeto            = std::atoi(argv[5]);
    const std::string outputFile = argv[6];
    const long seed              = std::atol(argv[7]);
    const long maxEvents         = (argc == 9) ? std::atol(argv[8]) : -1;

    if (mpiStatus != "on" && mpiStatus != "off") {
        std::cerr << "ERRO: mpi deve ser 'on' ou 'off'\n";
        return 1;
    }
    if (hooksMode != "on" && hooksMode != "off") {
        std::cerr << "ERRO: hooks deve ser 'on' ou 'off'\n";
        return 1;
    }
    if (seed < 1 || seed > 900000000) {
        std::cerr << "ERRO: seed fora de 1..900000000\n";
        return 1;
    }

    std::cout << "========== POWHEG+Pythia8 Validation ==========\n";
    std::cout << "Pythia8 version : " << PYTHIA_VERSION_INTEGER << "\n";
    std::cout << "LHE file        : " << lheFile << "\n";
    std::cout << "MPI             : " << mpiStatus << "\n";
    std::cout << "PowhegHooks     : " << hooksMode << "\n";
    std::cout << "nFinal / MPIveto: " << nFinal << " / " << mpiVeto << "\n";
    std::cout << "Output          : " << outputFile << "\n";

    Pythia pythia;
    Event& event = pythia.event;

    pythia.readString("Beams:frameType = 4");
    pythia.readString("Beams:LHEF = " + lheFile);
    pythia.readString("Tune:pp = 21");

    std::shared_ptr<PowhegHooks> powhegHooks;
    if (hooksMode == "on") {
        pythia.readString("SpaceShower:pTmaxMatch = 2");
        pythia.readString("TimeShower:pTmaxMatch = 2");
        pythia.readString("POWHEG:nFinal = " + std::to_string(nFinal));
        pythia.readString("POWHEG:veto = 1");
        pythia.readString("POWHEG:pTdef = 1");
        pythia.readString("POWHEG:emitted = 0");
        pythia.readString("POWHEG:pThard = 0");
        pythia.readString("POWHEG:pTemt = 0");
        pythia.readString("POWHEG:MPIveto = " + std::to_string(mpiVeto));
        pythia.readString("POWHEG:vetoCount = 3");
        powhegHooks = std::make_shared<PowhegHooks>();
        pythia.setUserHooksPtr(powhegHooks);
    }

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

    HepMC::Pythia8ToHepMC toHepMC;
    std::ostringstream buf;
    HepMC::IO_GenEvent hepmc_io(buf);
    GzipWriter gz(outputFile);

    long nGenerated = 0;
    long nFailed    = 0;

    while (true) {
        if (maxEvents > 0 && nGenerated >= maxEvents) break;
        if (!pythia.next()) {
            if (pythia.info.atEndOfFile()) break;
            ++nFailed;
            if (nFailed > 50) break;
            continue;
        }

        bool hasMuon = false, hasMuonBar = false;
        for (int i = 0; i < event.size(); ++i) {
            if (!event[i].isFinal()) continue;
            if (event[i].id() ==  13) hasMuon    = true;
            if (event[i].id() == -13) hasMuonBar = true;
        }
        if (!hasMuon || !hasMuonBar) continue;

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

    pythia.stat();

    std::ofstream meta(outputFile + ".meta.json");
    meta << "{\n"
         << "  \"pythia_version\": " << PYTHIA_VERSION_INTEGER << ",\n"
         << "  \"lhe_file\": \"" << lheFile << "\",\n"
         << "  \"mpi\": \"" << mpiStatus << "\",\n"
         << "  \"hooks\": \"" << hooksMode << "\",\n"
         << "  \"nFinal\": " << nFinal << ",\n"
         << "  \"MPIveto\": " << mpiVeto << ",\n"
         << "  \"seed\": " << seed << ",\n"
         << "  \"events_written\": " << nGenerated << ",\n"
         << "  \"events_failed\": " << nFailed << "\n"
         << "}\n";

    return 0;
}
