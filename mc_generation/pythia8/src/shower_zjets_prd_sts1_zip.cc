// =============================================================================
// shower_zjets_prd.cc
// Le eventos NLO do POWHEG (arquivo .lhe) e aplica parton shower,
// hadronizacao e MPI com Pythia8. Salva em formato HepMC2 comprimido
// (.hepmc.gz) usando zlib diretamente — sem dependencia de Boost.
//
// MODIFICACOES em relacao a versao anterior:
//   1. Saida em .hepmc.gz via GzipWriter (wrapper zlib interno)
//   2. Evento comprimido para apenas particulas finais (main135 pattern)
//
// Compilar:
//   g++ -O2 shower_zjets_prd.cc -o shower_zjets_prd \
//       -I${PYTHIA8_INC} -I${HEPMC_INC} \
//       -L${PYTHIA8_LIB} -lpythia8 \
//       -L${HEPMC_LIB} -lHepMC -lHepMCfio \
//       -lz -ldl
//
// Uso:
//   ./shower_zjets_prd <lhe_file> <on|off> <output.hepmc.gz>
//
// Leitura posterior (Python):
//   import gzip
//   with gzip.open("output.hepmc.gz", "rt") as f: ...
//
// Leitura posterior (C++):
//   zcat output.hepmc.gz | seu_programa
//   ou com HepMC3: ReaderAsciiHepMC2 suporta gz nativamente
// =============================================================================

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"

#include <zlib.h>

#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>

using namespace Pythia8;

// =============================================================================
// GzipWriter
// Wrapper minimalista sobre gzFile (zlib).
//
// Estrategia:
//   HepMC::IO_GenEvent escreve num std::ostream. Usamos um std::ostringstream
//   como buffer intermediario. Apos cada evento chamamos flush_stream() para
//   descarregar o buffer no gzFile e limpa-lo para o proximo evento.
//   Isso evita subclassificar std::streambuf e funciona com qualquer versao
//   do HepMC2.
// =============================================================================
class GzipWriter {
public:
    explicit GzipWriter(const std::string& path)
        : gz_(gzopen(path.c_str(), "wb9"))  // nivel 9 = compressao maxima
    {
        if (!gz_)
            throw std::runtime_error("GzipWriter: nao abriu " + path);
    }

    ~GzipWriter() { if (gz_) gzclose(gz_); }

    // Escreve o conteudo do ostringstream no gz e limpa o buffer.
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

    if (argc != 5) {
        std::cerr << "Uso: " << argv[0]
                  << " <lhe_file> <on|off> <output.hepmc.gz> <seed>\n";
        return 1;
    }

    const std::string lheFile    = argv[1];
    const std::string mpiStatus  = argv[2];
    const std::string outputFile = argv[3];
    const long seed = std::atol(argv[4]);

    if (seed < 1 || seed > 900000000) {
        std::cerr << "ERRO: seed fora do intervalo valido do Pythia8 (1..900000000): "
                   << seed << "\n";
        return 1;
    }

    if (mpiStatus != "on" && mpiStatus != "off") {
        std::cerr << "ERRO: segundo argumento deve ser 'on' ou 'off'\n";
        return 1;
    }

    std::cout << "========== POWHEG+Pythia8 Shower (gz) ==========\n";
    std::cout << "LHE file : " << lheFile    << "\n";
    std::cout << "MPI      : " << mpiStatus  << "\n";
    std::cout << "Output   : " << outputFile << "\n";
    std::cout << "Mode     : final-state only + gzip (level 9)\n";

    // =========================================================================
    // Pythia8
    // =========================================================================
    Pythia pythia;
    Event& event = pythia.event;

    pythia.readString("Beams:frameType = 4");
    pythia.readString("Beams:LHEF = " + lheFile);

    pythia.readString("Tune:pp = 21");          // ATLAS A14 + NNPDF2.3LO

    pythia.readString("POWHEG:nFinal = 2");
    pythia.readString("POWHEG:veto = 1");
    pythia.readString("POWHEG:pTdef = 1");
    pythia.readString("POWHEG:emitted = 0");
    pythia.readString("POWHEG:pThard = 0");
    pythia.readString("POWHEG:pTemt = 0");
    pythia.readString("POWHEG:MPIveto = 0");
    pythia.readString("POWHEG:vetoCount = 3");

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

    // =========================================================================
    // Saida: buffer em memoria -> gzip
    //
    // IO_GenEvent precisa de um std::ostream. Usamos ostringstream como buffer;
    // apos cada evento descarregamos no GzipWriter e limpamos o buffer.
    // =========================================================================
    HepMC::Pythia8ToHepMC toHepMC;
    std::ostringstream    buf;
    HepMC::IO_GenEvent    hepmc_io(buf);   // escreve no buffer em memoria
    GzipWriter            gz(outputFile);

    // =========================================================================
    // Loop de eventos
    // =========================================================================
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

        // Sanidade: par mu+mu- no estado final
        bool hasMuon = false, hasMuonBar = false;
        for (int i = 0; i < event.size(); ++i) {
            if (!event[i].isFinal()) continue;
            if (event[i].id() ==  13) hasMuon    = true;
            if (event[i].id() == -13) hasMuonBar = true;
        }
        if (!hasMuon || !hasMuonBar) continue;

        // =====================================================================
        // Compressao do event record: apenas particulas finais (main135 pattern)
        // Entradas 0-2 sao preservadas como ancora do sistema de feixe.
        // =====================================================================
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

        // =====================================================================
        // Escrever no buffer e descarregar no gz
        // =====================================================================
        HepMC::GenEvent* hepmcEvent = new HepMC::GenEvent();
        toHepMC.fill_next_event(pythia, hepmcEvent);
        hepmc_io << hepmcEvent;         // buffer em memoria
        delete hepmcEvent;

        gz.flush_stream(buf);           // ostringstream -> gzFile -> disco
        ++nGenerated;
    }

    // =========================================================================
    // Estatisticas
    // =========================================================================
    pythia.stat();

    std::cout << "\n========== SHOWER SUMMARY ==========\n";
    std::cout << "MPI status     : " << mpiStatus   << "\n";
    std::cout << "LHE file       : " << lheFile     << "\n";
    std::cout << "Output         : " << outputFile  << "\n";
    std::cout << "Seed           : " << seed        << "\n";
    std::cout << "Events written : " << nGenerated  << "\n";
    std::cout << "Events failed  : " << nFailed     << "\n";
    std::cout << "=====================================\n";

    return 0;
}