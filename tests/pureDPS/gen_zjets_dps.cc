#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cmath>

using namespace Pythia8;

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: ./generator <on|off|dps> <output.hepmc> <seed>\n";
        std::cerr << "  on   : SPS sample, MPI enabled  (standard analysis sample)\n";
        std::cerr << "  off  : SPS sample, MPI disabled (no-MPI baseline)\n";
        std::cerr << "  dps  : truth-clean DPS sample (SecondHard, MPI forced off)\n";
        return 1;
    }

    std::string mode       = argv[1];
    std::string outputName = argv[2];
    int seed = atoi(argv[3]) + 1;

    if (mode != "on" && mode != "off" && mode != "dps") {
        std::cerr << "Error: first argument must be 'on', 'off' or 'dps'\n";
        return 1;
    }

    Pythia pythia;

    // --- Feixe ---
    pythia.readString("Beams:idA = 2212");
    pythia.readString("Beams:idB = 2212");
    pythia.readString("Beams:eCM = 13000.");

    // --- Processo 1: Z/gamma* -> mu+ mu- (igual em todos os modos) ---
    pythia.readString("WeakSingleBoson:ffbar2gmZ = on");
    pythia.readString("23:onMode = off");
    pythia.readString("23:onIfAny = 13");
    pythia.readString("PhaseSpace:mHatMin = 50.");
    pythia.readString("PhaseSpace:mHatMax = 130.");

    // --- Tune ATLAS A14 + NNPDF2.3LO ---
    pythia.readString("Tune:pp = 21");

    // --- Shower / hadronizacao: sempre ligados ---
    pythia.readString("PartonLevel:ISR = on");
    pythia.readString("PartonLevel:FSR = on");
    pythia.readString("HadronLevel:Hadronize = on");

    // --- Configuracao dependente do modo ---
    bool isDPS = (mode == "dps");

    if (isDPS) {
        // Segundo hard process: dijato QCD forcado, independente do processo 1.
        pythia.readString("SecondHard:generate = on");
        pythia.readString("SecondHard:TwoJets = on");
        pythia.readString("PhaseSpace:sameForSecond = off");
        pythia.readString("PhaseSpace:pTHatMinSecond = 20.");
        // Sem nenhuma atividade MPI alem dos dois processos forcados:
        pythia.readString("PartonLevel:MPI = off");
        // Mantem os dois sistemas o mais independentes possivel
        // (ver ressalva sobre CR na explicacao em texto):
        pythia.readString("ColourReconnection:reconnect = off");
    } else {
        // Amostra SPS padrao: MPI ligado ou desligado conforme argv[1]
        pythia.readString("PartonLevel:MPI = " + mode);
    }

    // --- Seed unico por job ---
    pythia.readString("Random:setSeed = on");
    pythia.readString("Random:seed = " + std::to_string(seed));

    pythia.init();

    HepMC::Pythia8ToHepMC toHepMC;
    HepMC::IO_GenEvent ascii_io(outputName, std::ios::out);

    // Arquivo companheiro de truth, escrito apenas em modo DPS.
    // Guarda, por evento aceito, os 4-momentos dos dois partons de
    // saida do SEGUNDO hard process (referencia de verdade usada no
    // matching por dR feito depois, no worker Python).
    std::ofstream truthFile;
    if (isDPS) {
        std::string truthName = outputName + ".truth.txt";
        truthFile.open(truthName);
        truthFile << "# evtIdx weight px1 py1 pz1 E1 px2 py2 pz2 E2\n";
    }

    const int nEvents = 1000;
    int evtIdx = 0;
    for (int iEvent = 0; iEvent < nEvents; ++iEvent) {
        if (!pythia.next()) continue;

        if (isDPS) {
            // Identifica os dois partons de saida do segundo hard process:
            // status 21-29 marca linhas de documentacao/hard-process;
            // status == 23 marca particulas de saida de um hard subprocess.
            // O unico outgoing do processo 1 e o Z (id 23, um boson, nao
            // um quark/gluon), entao filtrar por sabor isola exatamente
            // os dois partons do segundo hard, sem depender de indices fixos.
            std::vector<int> idxOut;
            for (int i = 0; i < pythia.process.size(); ++i) {
                Particle& p = pythia.process[i];
                if (p.status() != 23) continue;
                int id = p.id();
                bool isParton = (std::abs(id) <= 6) || (id == 21);
                if (isParton) idxOut.push_back(i);
            }

            if (idxOut.size() == 2) {
                Particle& p1 = pythia.process[idxOut[0]];
                Particle& p2 = pythia.process[idxOut[1]];
                double w = pythia.info.weight();
                truthFile << evtIdx << " " << w << " "
                          << p1.px() << " " << p1.py() << " " << p1.pz() << " " << p1.e() << " "
                          << p2.px() << " " << p2.py() << " " << p2.pz() << " " << p2.e() << "\n";
            } else {
                // Falha na checagem de sanidade (nao deveria ocorrer normalmente):
                // marca com uma linha de flag para o worker pular esse evento.
                std::cerr << "WARNING: event " << evtIdx
                          << " has " << idxOut.size()
                          << " second-hard outgoing partons (expected 2) - skipping truth\n";
                truthFile << evtIdx << " -1 0 0 0 0 0 0 0 0\n";
            }
        }

        HepMC::GenEvent* hepmcEvent = new HepMC::GenEvent();
        hepmcEvent->set_event_number(evtIdx);
        toHepMC.fill_next_event(pythia, hepmcEvent);
        ascii_io << hepmcEvent;
        delete hepmcEvent;

        ++evtIdx;
    }

    if (isDPS) truthFile.close();

    pythia.stat();
    std::cout << "Simulacao finalizada: " << outputName
               << " (mode=" << mode << ", eventos aceitos=" << evtIdx << ")" << std::endl;
    return 0;
}