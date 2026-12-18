// =============================================================================
// gen_z.cc — ingrediente "Z-only" para event mixing (MC closure test)
// MPI OFF por padrao: e' o pedaco de UM unico hard scatter (Z), sem torre
// de MPI propria, para nao contar underlying event em dobro apos o mixing.
// =============================================================================
#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"
#include <zlib.h>
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>

using namespace Pythia8;

class GzipWriter {
public:
    explicit GzipWriter(const std::string& path)
        : gz_(gzopen(path.c_str(), "wb9")) {
        if (!gz_) throw std::runtime_error("GzipWriter: nao abriu " + path);
    }
    ~GzipWriter() { if (gz_) gzclose(gz_); }
    void flush_stream(std::ostringstream& ss) {
        const std::string& s = ss.str();
        if (s.empty()) return;
        if (gzwrite(gz_, s.data(), static_cast<unsigned>(s.size())) == 0)
            throw std::runtime_error("GzipWriter: gzwrite falhou");
        ss.str(""); ss.clear();
    }
private:
    gzFile gz_;
};

int main(int argc, char* argv[]) {
    if (argc != 5) {
        std::cerr << "Uso: " << argv[0]
                  << " <on/off> <output.hepmc.gz> <seed> <nEvents>\n";
        return 1;
    }
    std::string mpiStatus  = argv[1];   // recomendado: "off" para o mixing
    std::string outputName = argv[2];
    long seed              = std::atol(argv[3]);
    int  nEvents           = std::atoi(argv[4]);

    if (seed < 1 || seed > 900000000) {
        std::cerr << "ERRO: seed fora do intervalo valido (1..900000000)\n";
        return 1;
    }

    Pythia pythia;
    Event& event = pythia.event;

    pythia.readString("Beams:idA = 2212");
    pythia.readString("Beams:idB = 2212");
    pythia.readString("Beams:eCM = 13000.");

    // Apenas Z/gamma* -> mu+ mu-
    pythia.readString("WeakSingleBoson:ffbar2gmZ = on");
    pythia.readString("23:onMode = off");
    pythia.readString("23:onIfAny = 13");
    pythia.readString("PhaseSpace:mHatMin = 50.");
    pythia.readString("PhaseSpace:mHatMax = 130.");

    pythia.readString("Tune:pp = 21");   // ATLAS A14 + NNPDF2.3LO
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
    GzipWriter gz(outputName);

    int nGenerated = 0, nFailed = 0;

    for (int iEvent = 0; iEvent < nEvents; ++iEvent) {
        if (!pythia.next()) { ++nFailed; continue; }

        // Sanidade: par mu+mu- no estado final
        bool hasMuon = false, hasMuonBar = false;
        for (int i = 0; i < event.size(); ++i) {
            if (!event[i].isFinal()) continue;
            if (event[i].id() ==  13) hasMuon    = true;
            if (event[i].id() == -13) hasMuonBar = true;
        }
        if (!hasMuon || !hasMuonBar) continue;

        // Compressao: apenas particulas finais (status=1), main135 pattern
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
    std::cout << "Z sample: " << nGenerated << " eventos escritos, "
              << nFailed << " falhas\n";
    return 0;
}