#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"
#include <iostream>
using namespace Pythia8;

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: ./generator <on/off> <output.hepmc> <seed>\n";
        return 1;
    }
    std::string mpiStatus = argv[1];
    std::string outputName = argv[2];
    int seed = atoi(argv[3]) + 1;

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

    // Parton showers e hadronizacao
    pythia.readString("PartonLevel:ISR = on");
    pythia.readString("PartonLevel:FSR = on");
    pythia.readString("HadronLevel:Hadronize = on");

    // MPI ligado ou desligado conforme argumento
    pythia.readString("PartonLevel:MPI = " + mpiStatus);

    // Seed unico por job
    pythia.readString("Random:setSeed = on");
    pythia.readString("Random:seed = " + std::to_string(seed));

    pythia.init();

    HepMC::Pythia8ToHepMC toHepMC;
    HepMC::IO_GenEvent ascii_io(outputName, std::ios::out);

    const int nEvents = 100000;
    for (int iEvent = 0; iEvent < nEvents; ++iEvent) {
        if (!pythia.next()) continue;
        HepMC::GenEvent* hepmcEvent = new HepMC::GenEvent();
        toHepMC.fill_next_event(pythia, hepmcEvent);
        ascii_io << hepmcEvent;
        delete hepmcEvent;
    }

    pythia.stat();
    std::cout << "Simulacao finalizada: " << outputName << std::endl;
    return 0;
}