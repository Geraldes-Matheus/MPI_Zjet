// =============================================================================
// shower_zjets_prd.cc
// Le eventos NLO do POWHEG (arquivo .lhe) e aplica parton shower,
// hadronizacao e MPI com Pythia8. Salva em formato HepMC2 (.hepmc).
//
// Este codigo e para POWHEG+Pythia8 — completamente diferente do
// Pythia8 standalone. As diferencas criticas sao:
//   1. Beams:frameType = 4 (le LHE, nao gera processo internamente)
//   2. POWHEG:veto = 1 (evita double-counting do primeiro jato)
//   3. NAO redecai o Z (ja vem decaido no LHE)
//   4. NAO usa WeakSingleBoson:ffbar2gmZ (processo vem do LHE)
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

    std::string lheFile    = argv[1];  // caminho do .lhe do POWHEG
    std::string mpiStatus  = argv[2];  // "on" ou "off"
    std::string outputFile = argv[3];  // nome do .hepmc de saida

    if (mpiStatus != "on" && mpiStatus != "off") {
        std::cerr << "ERRO: segundo argumento deve ser 'on' ou 'off'\n";
        return 1;
    }

    std::cout << "========== POWHEG+Pythia8 Shower ==========\n";
    std::cout << "LHE file : " << lheFile    << "\n";
    std::cout << "MPI      : " << mpiStatus  << "\n";
    std::cout << "Output   : " << outputFile << "\n";

    Pythia pythia;

    // =========================================================================
    // 1. LEITURA DO LHE DO POWHEG
    // frameType = 4: le eventos de arquivo LHE
    // O processo duro (Z + jato NLO) vem do LHE 
    // =========================================================================
    pythia.readString("Beams:frameType = 4");
    pythia.readString("Beams:LHEF = " + lheFile);

    // =========================================================================
    // 2. TUNE ATLAS A14 COM NNPDF2.3LO
    // Tune:pp = 21 = ATLAS A14
    // Este tune define os parametros de MPI, ISR, FSR, hadronizacao
    //
    // NOTA sobre PDF:
    // O POWHEG ja usou NNPDF2.3LO (ID 246800) para o processo duro.
    // O Pythia8 usa o PDF do tune para o shower e MPI.
    // No ATLAS A14, o PDF do shower e NNPDF2.3LO (consistente com POWHEG).
    // =========================================================================
    pythia.readString("Tune:pp = 21");

    // =========================================================================
    // 3. POWHEG VETO — CRITICO para evitar double-counting
    //
    //
    // O veto instrui o Pythia8 a rejeitar qualquer emissao de shower
    // mais dura que a emissao mais dura do POWHEG (pThard do LHE).
    //
    // nFinal = 1: numero de particulas COLORIDAS no estado final do LHE
    //   Para Zj: apenas o jato (quarks/gluons) tem cor.
    //   O Z e os muons sao incolores — nao contam.
    //
    // veto = 1: ativa o veto do shower
    // pTdef = 1: usa a definicao de pT do POWHEG para o veto
    // emitted = 0: veta emissoes da particula emitida (mais conservador)
    // pThard = 0: usa pThard do LHE como escala de veto
    // pTemt = 0: usa pT do emitido como escala
    // MPIveto = 1: aplica veto tambem no MPI (evita double-counting no UE)
    // =========================================================================
    pythia.readString("POWHEG:nFinal = 1");
    pythia.readString("POWHEG:veto = 1");
    pythia.readString("POWHEG:pTdef = 1");
    pythia.readString("POWHEG:emitted = 0");
    pythia.readString("POWHEG:pThard = 0");
    pythia.readString("POWHEG:pTemt = 0");
    pythia.readString("POWHEG:MPIveto = 1");

    // =========================================================================
    // 4. PARTON SHOWER E HADRONIZACAO
    // ISR e FSR ligados
    // =========================================================================
    pythia.readString("PartonLevel:ISR = on");
    pythia.readString("PartonLevel:FSR = on");
    pythia.readString("HadronLevel:Hadronize = on");

    // =========================================================================
    // 5. MPI — ligado ou desligado conforme argumento
    // Esta e a variavel central da analise:
    //   MPI on  = Default (fisico, inclui interacoes multiplas)
    //   MPI off = referencia sem MPI (mostra o efeito do MPI)
    // =========================================================================
    pythia.readString("PartonLevel:MPI = " + mpiStatus);

    // =========================================================================
    // 6. DECAIMENTO DO Z
    // NAO redecair o Z aqui. O Z ja vem decaido em mu+mu- no LHE do POWHEG.
    //
    // O Pythia8 com Beams:frameType = 4 respeita o decaimento do LHE.
    // Apenas deixar o Pythia8 processar os muons que ja estao no LHE.
    // =========================================================================
    // ( nenhuma linha sobre decaimento do Z)

    // =========================================================================
    // 7. SEED
    // Com frameType = 4, a sequencia de eventos ja esta determinada pelo LHE.
    // A seed do Pythia8 so afeta o shower/hadronizacao/MPI.
    // Deixar o Pythia8 usar a seed interna (derivada do LHE).
    // =========================================================================
    pythia.readString("Random:setSeed = off");

    // =========================================================================
    // INICIALIZACAO
    // =========================================================================
    if (!pythia.init()) {
        std::cerr << "ERRO: Pythia8 nao inicializou!\n";
        return 1;
    }

    // =========================================================================
    // SAIDA HEPMC
    // =========================================================================
    HepMC::Pythia8ToHepMC toHepMC;
    HepMC::IO_GenEvent ascii_io(outputFile, std::ios::out);

    // =========================================================================
    // LOOP DE EVENTOS
    // =========================================================================
    int nGenerated = 0;
    int nFailed    = 0;

    while (true) {
        if (!pythia.next()) {
            if (pythia.info.atEndOfFile()) break;  // fim do LHE
            ++nFailed;
            if (nFailed > 50) {
                std::cerr << "ERRO: muitos eventos falharam (" << nFailed << ")\n";
                break;
            }
            continue;
        }

        // Verificar que tem pelo menos um par mu+mu- no estado final
        // (sanidade — o LHE do POWHEG ja garante isso)
        bool hasMuon = false, hasMuonBar = false;
        for (int i = 0; i < pythia.event.size(); ++i) {
            if (!pythia.event[i].isFinal()) continue;
            if (pythia.event[i].id() ==  13) hasMuon    = true;
            if (pythia.event[i].id() == -13) hasMuonBar = true;
        }
        if (!hasMuon || !hasMuonBar) continue;

        // Escrever no HepMC
        HepMC::GenEvent* hepmcEvent = new HepMC::GenEvent();
        toHepMC.fill_next_event(pythia, hepmcEvent);
        ascii_io << hepmcEvent;
        delete hepmcEvent;
        ++nGenerated;
    }

    // =========================================================================
    // ESTATISTICAS
    // =========================================================================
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
