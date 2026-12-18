
 // gen_zj_prd_sps_zip.cc

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"

#include <zlib.h>

#include <cstdlib>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>

using namespace Pythia8;

// =============================================================================
// GzipWriter – escrita comprimida com zlib
// =============================================================================
class GzipWriter {
public:
    explicit GzipWriter(const std::string& path)
        : gz_(gzopen(path.c_str(), "wb9"))
    {
        if (!gz_)
            throw std::runtime_error("GzipWriter: não abriu " + path);
    }

    ~GzipWriter() {
        if (gz_) gzclose(gz_);
    }

    GzipWriter(const GzipWriter&) = delete;
    GzipWriter& operator=(const GzipWriter&) = delete;

    void flush_stream(std::ostringstream& ss) {
        const std::string s = ss.str();

        if (s.empty()) return;

        const int written = gzwrite(
            gz_, s.data(), static_cast<unsigned>(s.size())
        );

        if (written != static_cast<int>(s.size())) {
            throw std::runtime_error("GzipWriter: gzwrite falhou");
        }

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
        std::cerr
            << "Usage: ./generator <on/off> <output.hepmc.gz> <seed>\n";
        return 1;
    }

    const std::string mpiStatus = argv[1];
    const std::string outputName = argv[2];
    const int seed = std::atoi(argv[3]);

    if (mpiStatus != "on" && mpiStatus != "off") {
        std::cerr
            << "Error: first argument must be 'on' or 'off'\n";
        return 1;
    }

    Pythia pythia;

    // -------------------------------------------------------------------------
    // Feixes e processo
    // -------------------------------------------------------------------------
    pythia.readString("Beams:idA = 2212");
    pythia.readString("Beams:idB = 2212");
    pythia.readString("Beams:eCM = 13000.");

    // Z/gamma* -> mu+ mu-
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

    // MPI ligado/desligado conforme argumento
    pythia.readString("PartonLevel:MPI = " + mpiStatus);

    // Seed
    pythia.readString("Random:setSeed = on");
    pythia.readString("Random:seed = " + std::to_string(seed));

    pythia.init();

    HepMC::Pythia8ToHepMC toHepMC;

    // -------------------------------------------------------------------------
    // Buffer e saída HepMC comprimida
    // -------------------------------------------------------------------------
    std::ostringstream buf;
    HepMC::IO_GenEvent hepmc_io(buf);
    GzipWriter gz(outputName);

    const int nEvents = 100000;

    // -------------------------------------------------------------------------
    // Contadores gerais
    // -------------------------------------------------------------------------
    long long nGenerated = 0;
    long long nFailed = 0;

    // -------------------------------------------------------------------------
    // Contadores de status do registro Pythia
    //
    // São contadas partículas do registro pythia.event.
    // Usamos abs(status), para incluir status positivos e negativos.
    // -------------------------------------------------------------------------
    long long nStatus33 = 0;
    long long nStatus34 = 0;

    long long nStatus33Parton = 0;
    long long nStatus34Parton = 0;

    long long nStatus33Saved77 = 0;
    long long nStatus34Saved77 = 0;
    long long nStatus77Saved = 0;

    // Eventos com pelo menos uma partícula de cada categoria
    long long nEventsWith33 = 0;
    long long nEventsWith34 = 0;
    long long nEventsWith77 = 0;

    // -------------------------------------------------------------------------
    // Contadores de MPI por evento
    // -------------------------------------------------------------------------
    long long nMPIEquals2 = 0;
    long long nMPIGreaterEqual2 = 0;

    // Distribuição adicional de nMPI
    long long nMPIEquals0 = 0;
    long long nMPIEquals1 = 0;

    // -------------------------------------------------------------------------
    // Loop de geração
    // -------------------------------------------------------------------------
    for (int iEvent = 0; iEvent < nEvents; ++iEvent) {

        if (!pythia.next()) {
            ++nFailed;
            continue;
        }

        ++nGenerated;

        // ---------------------------------------------------------------------
        // Contar nMPI() por evento
        // ---------------------------------------------------------------------
        const int nMPI = pythia.info.nMPI();

        if (nMPI == 0) ++nMPIEquals0;
        if (nMPI == 1) ++nMPIEquals1;

        if (nMPI == 2) ++nMPIEquals2;
        if (nMPI >= 2) ++nMPIGreaterEqual2;

        // ---------------------------------------------------------------------
        // Converter o evento original para HepMC
        // ---------------------------------------------------------------------
        HepMC::GenEvent* hepmcEvent = new HepMC::GenEvent();

        toHepMC.fill_next_event(pythia, hepmcEvent);

        // ---------------------------------------------------------------------
        // Selecionar pártons com |status| = 33 ou 34.
        //
        // As cópias são adicionadas com status HepMC = 77.
        // ---------------------------------------------------------------------
        HepMC::GenVertex* vt = new HepMC::GenVertex();
        hepmcEvent->add_vertex(vt);

        long long eventStatus33 = 0;
        long long eventStatus34 = 0;
        long long eventStatus77 = 0;

        for (int i = 0; i < pythia.event.size(); ++i) {

            const int st = std::abs(pythia.event[i].status());

            const bool isStatus33 = (st == 33);
            const bool isStatus34 = (st == 34);

            if (!isStatus33 && !isStatus34)
                continue;

            // Contar partículas com status 33/34, sejam pártons ou não.
            if (isStatus33) {
                ++nStatus33;
                ++eventStatus33;
            }

            if (isStatus34) {
                ++nStatus34;
                ++eventStatus34;
            }

            // Somente pártons são copiados para o HepMC com status 77.
            if (!pythia.event[i].isParton())
                continue;

            if (isStatus33) ++nStatus33Parton;
            if (isStatus34) ++nStatus34Parton;

            HepMC::GenParticle* particle77 = new HepMC::GenParticle(
                HepMC::FourVector(
                    pythia.event[i].px(),
                    pythia.event[i].py(),
                    pythia.event[i].pz(),
                    pythia.event[i].e()
                ),
                pythia.event[i].id(),
                77
            );

            vt->add_particle_out(particle77);

            // Contar as partículas efetivamente adicionadas ao evento.
            ++nStatus77Saved;
            ++eventStatus77;

            if (isStatus33) ++nStatus33Saved77;
            if (isStatus34) ++nStatus34Saved77;
        }

        // ---------------------------------------------------------------------
        // Contadores de eventos com partículas selecionadas
        // ---------------------------------------------------------------------
        if (eventStatus33 > 0) ++nEventsWith33;
        if (eventStatus34 > 0) ++nEventsWith34;
        if (eventStatus77 > 0) ++nEventsWith77;

        // ---------------------------------------------------------------------
        // Escrever o evento HepMC no buffer e no gzip
        // ---------------------------------------------------------------------
        hepmc_io << hepmcEvent;

        delete hepmcEvent;

        gz.flush_stream(buf);
    }

    // -------------------------------------------------------------------------
    // Estatísticas finais
    // -------------------------------------------------------------------------
    pythia.stat();

    std::cout << "\n"
              << "====================================================\n"
              << " RESUMO DA SIMULACAO\n"
              << "====================================================\n";

    std::cout << "Arquivo: " << outputName << '\n';
    std::cout << "MPI configurado: " << mpiStatus << '\n';
    std::cout << "Seed: " << seed << '\n';

    std::cout << "\n--- Eventos ---\n";
    std::cout << "Eventos solicitados: " << nEvents << '\n';
    std::cout << "Eventos gerados/escritos: " << nGenerated << '\n';
    std::cout << "Falhas em pythia.next(): " << nFailed << '\n';

    std::cout << "\n--- Status do registro Pythia ---\n";
    std::cout << "Particulas com |status| = 33: "
              << nStatus33 << '\n';
    std::cout << "Particulas com |status| = 34: "
              << nStatus34 << '\n';

    std::cout << "Particulas status 33 que sao partons: "
              << nStatus33Parton << '\n';
    std::cout << "Particulas status 34 que sao partons: "
              << nStatus34Parton << '\n';

    std::cout << "\n--- Copias adicionadas ao HepMC com status 77 ---\n";
    std::cout << "Copias de status 33 -> 77: "
              << nStatus33Saved77 << '\n';
    std::cout << "Copias de status 34 -> 77: "
              << nStatus34Saved77 << '\n';
    std::cout << "Total de particulas adicionadas com status 77: "
              << nStatus77Saved << '\n';

    std::cout << "\n--- Eventos com particulas selecionadas ---\n";
    std::cout << "Eventos com pelo menos um status 33: "
              << nEventsWith33 << '\n';
    std::cout << "Eventos com pelo menos um status 34: "
              << nEventsWith34 << '\n';
    std::cout << "Eventos com pelo menos uma copia status 77: "
              << nEventsWith77 << '\n';

    std::cout << "\n--- Multiplicidade MPI: pythia.info.nMPI() ---\n";
    std::cout << "Eventos com nMPI = 0: "
              << nMPIEquals0 << '\n';
    std::cout << "Eventos com nMPI = 1: "
              << nMPIEquals1 << '\n';
    std::cout << "Eventos com nMPI = 2: "
              << nMPIEquals2 << '\n';
    std::cout << "Eventos com nMPI >= 2: "
              << nMPIGreaterEqual2 << '\n';

    std::cout << "====================================================\n";
    std::cout << "Simulacao finalizada.\n";

    return 0;
}
