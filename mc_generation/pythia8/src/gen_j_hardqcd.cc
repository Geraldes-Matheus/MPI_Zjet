// =============================================================================
// gen_j_hardqcd.cc — ingrediente "jatos" para event mixing e para sigma_jet
//
// Gera QCD 2->2 (HardQCD:all) em UM bin de pTHat por execucao. Rode varios bins
// e passe todos os arquivos ao mix_events_worker.py.
//
// Papeis (duas configuracoes diferentes, mesmo executavel):
//   * MPI "off": um unico espalhamento (com ISR/FSR) por parceiro -> mixing.
//   * MPI "on" : jato inclusivo completo -> sigma_jet da Eq. 5 do PRL.
//     (Em MPI on, os bins particionam o evento pelo pTHat do 1o espalhamento;
//      os MPIs sao mais moles que ele. Para um dado ptj,min, o menor pTHatMin
//      usado precisa estar bem abaixo do corte: teste a estabilidade de
//      sigma_jet baixando o pTHatMin ate o resultado parar de mudar.)
//
// Uso:
//   ./gen_j_hardqcd <on/off> <output.hepmc.gz> <seed> <nEvents> <pTHatMin> <pTHatMax>
//   pTHatMax <= pTHatMin  =>  sem limite superior (ultimo bin).
//
// Saida extra: <output>.xsec.json, escrito DEPOIS de fechar o .gz (a presenca
// do sidecar indica arquivo completo). Peso de cada evento = sigma_gen/N_eventos.
// Eventos HepMC comprimidos: apenas particulas finais (status 1).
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
    if (argc != 7) {
        std::cerr << "Uso: " << argv[0]
                  << " <on/off> <output.hepmc.gz> <seed> <nEvents>"
                     " <pTHatMin> <pTHatMax>\n";
        return 1;
    }
    std::string mpiStatus  = argv[1];
    std::string outputName = argv[2];
    long   seed     = std::atol(argv[3]);
    int    nEvents  = std::atoi(argv[4]);
    double pTHatMin = std::atof(argv[5]);
    double pTHatMax = std::atof(argv[6]);

    if (mpiStatus != "on" && mpiStatus != "off") {
        std::cerr << "ERRO: primeiro argumento deve ser 'on' ou 'off'\n";
        return 1;
    }
    if (seed < 1 || seed > 900000000) {
        std::cerr << "ERRO: seed fora do intervalo valido (1..900000000)\n";
        return 1;
    }
    if (pTHatMin <= 0.) {
        std::cerr << "ERRO: pTHatMin deve ser > 0\n";
        return 1;
    }
    if (pTHatMax <= pTHatMin) pTHatMax = -1.;   // sem limite superior

    Pythia pythia;
    Event& event = pythia.event;

    pythia.readString("Beams:idA = 2212");
    pythia.readString("Beams:idB = 2212");
    pythia.readString("Beams:eCM = 13000.");

    pythia.readString("HardQCD:all = on");
    pythia.readString("PhaseSpace:pTHatMin = " + std::to_string(pTHatMin));
    pythia.readString("PhaseSpace:pTHatMax = " + std::to_string(pTHatMax));

    pythia.readString("Tune:pp = 21");   // ATLAS A14 + NNPDF2.3LO (confira no log)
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

    int nGenerated = 0, nFailed = 0;

    {   // escopo: o .gz e' fechado ao sair, ANTES de escrever o sidecar
        HepMC::Pythia8ToHepMC toHepMC;
        std::ostringstream buf;
        HepMC::IO_GenEvent hepmc_io(buf);
        GzipWriter gz(outputName);

        for (int iEvent = 0; iEvent < nEvents; ++iEvent) {
            if (!pythia.next()) { ++nFailed; continue; }

            // Compressao: apenas particulas finais (status 1)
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
    xs << std::setprecision(12);
    xs << "{\n"
       << "  \"sigma_gen_mb\": " << pythia.info.sigmaGen() << ",\n"
       << "  \"sigma_err_mb\": " << pythia.info.sigmaErr() << ",\n"
       << "  \"n_accepted\": "   << pythia.info.nAccepted() << ",\n"
       << "  \"n_written\": "    << nGenerated << ",\n"
       << "  \"n_failed\": "     << nFailed << ",\n"
       << "  \"pthat_min\": "    << pTHatMin << ",\n"
       << "  \"pthat_max\": "    << pTHatMax << ",\n"
       << "  \"mpi\": \""        << mpiStatus << "\",\n"
       << "  \"seed\": "         << seed << "\n"
       << "}\n";
    xs.close();

    std::cout << "Jet sample (pTHat " << pTHatMin << "-" << pTHatMax
              << ", MPI " << mpiStatus << "): " << nGenerated
              << " eventos escritos, " << nFailed << " falhas, sigma_gen = "
              << pythia.info.sigmaGen() << " mb\n";
    return 0;
}
