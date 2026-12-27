// =============================================================================
// shower_zjets_prd.cc
// Le eventos NLO do POWHEG (arquivo .lhe) e aplica parton shower,
// hadronizacao e MPI com Pythia8. Salva em formato HepMC2 (.hepmc).
//
// MODIFICACAO: comprime o recorde de eventos para manter apenas
// particulas finais (isFinal()), seguindo o exemplo main135.cc da Pythia8.
// Isso reduz drasticamente o tamanho do arquivo .hepmc.
//
// Compilar:
//   g++ -O2 shower_zjets_prd.cc -o shower_zjets_prd \
//       -I${PYTHIA8_INC} -I${HEPMC_INC} \
//       -L${PYTHIA8_LIB} -lpythia8 \
//       -L${HEPMC_LIB} -lHepMC -lHepMCfio -ldl
//
// Uso:
//   ./shower_zjets_prd <lhe_file> <on|off> <output.hepmc>
// =============================================================================

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"
#include <iostream>
#include <string>

using namespace Pythia8;

int main(int argc, char* argv[]) {

    if (argc != 4) {
        std::cerr << "Uso: " << argv[0]
                  << " <lhe_file> <on|off> <output.hepmc>\n";
        return 1;
    }

    std::string lheFile    = argv[1];
    std::string mpiStatus  = argv[2];
    std::string outputFile = argv[3];

    if (mpiStatus != "on" && mpiStatus != "off") {
        std::cerr << "ERRO: segundo argumento deve ser 'on' ou 'off'\n";
        return 1;
    }

    std::cout << "========== POWHEG+Pythia8 Shower (compressed) ==========\n";
    std::cout << "LHE file : " << lheFile    << "\n";
    std::cout << "MPI      : " << mpiStatus  << "\n";
    std::cout << "Output   : " << outputFile << "\n";

    Pythia pythia;

    // 1. Leitura do LHE
    pythia.readString("Beams:frameType = 4");
    pythia.readString("Beams:LHEF = " + lheFile);

    // 2. Tune ATLAS A14
    pythia.readString("Tune:pp = 21");

    // 3. POWHEG veto
    pythia.readString("POWHEG:nFinal = 1");
    pythia.readString("POWHEG:veto = 1");
    pythia.readString("POWHEG:pTdef = 1");
    pythia.readString("POWHEG:emitted = 0");
    pythia.readString("POWHEG:pThard = 0");
    pythia.readString("POWHEG:pTemt = 0");
    pythia.readString("POWHEG:MPIveto = 1");

    // 4. Parton shower e hadronizacao
    pythia.readString("PartonLevel:ISR = on");
    pythia.readString("PartonLevel:FSR = on");
    pythia.readString("HadronLevel:Hadronize = on");

    // 5. MPI (on/off)
    pythia.readString("PartonLevel:MPI = " + mpiStatus);

    // 6. Nao redecai o Z (ja vem decaido do LHE)
    // 7. Seed: off
    pythia.readString("Random:setSeed = off");

    // Inicializacao
    if (!pythia.init()) {
        std::cerr << "ERRO: Pythia8 nao inicializou!\n";
        return 1;
    }

    // Saida HepMC
    HepMC::Pythia8ToHepMC toHepMC;
    HepMC::IO_GenEvent ascii_io(outputFile, std::ios::out);

    int nGenerated = 0;
    int nFailed    = 0;

    while (true) {
        if (!pythia.next()) {
            if (pythia.info.atEndOfFile()) break;
            ++nFailed;
            if (nFailed > 50) {
                std::cerr << "ERRO: muitos eventos falharam (" << nFailed << ")\n";
                break;
            }
            continue;
        }

        // Verificar presenca do par mu+mu-
        bool hasMuon = false, hasMuonBar = false;
        for (int i = 0; i < pythia.event.size(); ++i) {
            if (!pythia.event[i].isFinal()) continue;
            if (pythia.event[i].id() ==  13) hasMuon    = true;
            if (pythia.event[i].id() == -13) hasMuonBar = true;
        }
        if (!hasMuon || !hasMuonBar) continue;

        // ============================================================
        // COMPRESSAO DO EVENTO: mantem apenas particulas finais
        // Baseado no exemplo main135.cc
        // ============================================================
        int sizeOld = pythia.event.size();
        int sizeNew = 3;   // indices 0,1,2 sao os beams e o sistema de interacao
        for (int i = 3; i < sizeOld; ++i) {
            if (pythia.event[i].isFinal()) {
                pythia.event[sizeNew] = pythia.event[i];
                // Relacoes de mae nao sao mais relevantes; apontamos para os beams
                pythia.event[sizeNew].mothers(1, 2);
                ++sizeNew;
            }
        }
        pythia.event.popBack(sizeOld - sizeNew);
        // Atualiza as filhas dos beams
        pythia.event[1].daughters(3, sizeNew - 1);
        pythia.event[2].daughters(3, sizeNew - 1);
        // ============================================================

        // Escrever evento comprimido no HepMC
        HepMC::GenEvent* hepmcEvent = new HepMC::GenEvent();
        toHepMC.fill_next_event(pythia, hepmcEvent);
        ascii_io << hepmcEvent;
        delete hepmcEvent;
        ++nGenerated;
    }

    pythia.stat();

    std::cout << "\n========== SHOWER SUMMARY ==========\n";
    std::cout << "MPI status     : " << mpiStatus   << "\n";
    std::cout << "LHE file       : " << lheFile     << "\n";
    std::cout << "Output         : " << outputFile  << "\n";
    std::cout << "Events written : " << nGenerated  << "\n";
    std::cout << "Events failed  : " << nFailed     << "\n";
    std::cout << "=====================================\n";

    return 0;
}
