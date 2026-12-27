// gen_zj_prd_zip.cc

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"
#include <zlib.h>
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>

using namespace Pythia8;

// =============================================================================
// GzipWriter – wrapper para zlib (cópia do código 1)
// =============================================================================
class GzipWriter {
public:
    explicit GzipWriter(const std::string& path)
        : gz_(gzopen(path.c_str(), "wb9"))  // nível 9 = compressão máxima
    {
        if (!gz_)
            throw std::runtime_error("GzipWriter: não abriu " + path);
    }

    ~GzipWriter() { if (gz_) gzclose(gz_); }

    // Escreve o conteúdo do ostringstream no gz e limpa o buffer.
    void flush_stream(std::ostringstream& ss) {
        const std::string& s = ss.str();
        if (s.empty()) return;
        if (gzwrite(gz_, s.data(), static_cast<unsigned>(s.size())) == 0)
            throw std::runtime_error("GzipWriter: gzwrite falhou");
        ss.str("");
        ss.clear();
    }

private:
    gzFile gz_;
};

// =============================================================================
// main
// =============================================================================
int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: ./generator <on/off> <output.hepmc.gz> <seed>\n";
        return 1;
    }
    std::string mpiStatus = argv[1];
    std::string outputName = argv[2];
    int seed = std::atoi(argv[3]);

    if (mpiStatus != "on" && mpiStatus != "off") {
        std::cerr << "Error: first argument must be 'on' or 'off'\n";
        return 1;
    }

    Pythia pythia;

    // --- Feixe e processo ---
    pythia.readString("Beams:idA = 2212");
    pythia.readString("Beams:idB = 2212");
    pythia.readString("Beams:eCM = 13000.");

    // Processo Z/gamma* -> mu+ mu-
    pythia.readString("WeakSingleBoson:ffbar2gmZ = on");
    pythia.readString("23:onMode = off");
    pythia.readString("23:onIfAny = 13");
    pythia.readString("PhaseSpace:mHatMin = 50.");
    pythia.readString("PhaseSpace:mHatMax = 130.");

    // Tune ATLAS A14 + NNPDF2.3LO
    pythia.readString("Tune:pp = 21");

    // Parton showers e hadronização
    pythia.readString("PartonLevel:ISR = on");
    pythia.readString("PartonLevel:FSR = on");
    pythia.readString("HadronLevel:Hadronize = on");

    // MPI ligado ou desligado conforme argumento
    pythia.readString("PartonLevel:MPI = " + mpiStatus);

    // Seed único por job
    pythia.readString("Random:setSeed = on");
    pythia.readString("Random:seed = " + std::to_string(seed));

    pythia.init();

    HepMC::Pythia8ToHepMC toHepMC;

    // Buffer em memória + escritor gzip
    std::ostringstream buf;
    HepMC::IO_GenEvent hepmc_io(buf);   // escreve no buffer
    GzipWriter gz(outputName);

    const int nEvents = 100000;
    int nGenerated = 0;
    int nFailed = 0;

    for (int iEvent = 0; iEvent < nEvents; ++iEvent) {
        if (!pythia.next()) {
            ++nFailed;
            continue;
        }

        HepMC::GenEvent* hepmcEvent = new HepMC::GenEvent();
        toHepMC.fill_next_event(pythia, hepmcEvent);
        hepmc_io << hepmcEvent;          // escreve no buffer
        delete hepmcEvent;

        gz.flush_stream(buf);            // despeja o buffer para o arquivo .gz
        ++nGenerated;
    }

    pythia.stat();

    std::cout << "Simulação finalizada: " << outputName << std::endl;
    std::cout << "Eventos escritos: " << nGenerated << ", falhas: " << nFailed << std::endl;

    return 0;
}
