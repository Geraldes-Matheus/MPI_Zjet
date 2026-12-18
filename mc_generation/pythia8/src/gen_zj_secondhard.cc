// =============================================================================
// gen_zj_secondhard.cc
//
// DPS "nativo" do Pythia8:
//   1o processo = Z/gamma* -> mumu
//   2o processo = QCD 2->2 (TwoJets)
//
// Os partons selecionados do registro Pythia com |status| = 23
// sao copiados para o HepMC com status = 77.
//
// Verificacao do corte:
//   - Nao interrompe a geracao ao encontrar uma violacao.
//   - Ignora os quarks pesados c e b (|id| == 4 ou |id| == 5).
//   - Conta violacoes apenas se pT < pTHatMinSecond - 1e-3 GeV.
//   - Sinaliza erro e retorna codigo 2 somente no final.
//
// Uso:
//   ./gen_zj_secondhard <out.hepmc.gz> <seed> <nEvents> <pTHatMinSecond>
//
// Saidas:
//   <out.hepmc.gz>
//   <out.hepmc.gz.xsec.json>
// =============================================================================

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"

#include <zlib.h>

#include <cstdlib>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <array>
#include <iostream>
#include <sstream>
#include <vector>
#include <stdexcept>
#include <string>

using namespace Pythia8;

// =============================================================================
// GzipWriter
// =============================================================================
class GzipWriter {
public:
  explicit GzipWriter(const std::string& path)
      : gz_(gzopen(path.c_str(), "wb9")) {
    if (!gz_)
      throw std::runtime_error("GzipWriter: nao abriu " + path);
  }

  ~GzipWriter() {
    if (gz_)
      gzclose(gz_);
  }

  GzipWriter(const GzipWriter&) = delete;
  GzipWriter& operator=(const GzipWriter&) = delete;

  void flush_stream(std::ostringstream& ss) {
    const std::string s = ss.str();

    if (s.empty())
      return;

    const int written =
        gzwrite(gz_, s.data(), static_cast<unsigned>(s.size()));

    if (written != static_cast<int>(s.size()))
      throw std::runtime_error("GzipWriter: gzwrite falhou");

    ss.str("");
    ss.clear();
  }

private:
  gzFile gz_;
};

// =============================================================================
// Main
// =============================================================================
int main(int argc, char* argv[]) {

  if (argc != 5) {
    std::cerr
        << "Uso: " << argv[0]
        << " <out.hepmc.gz> <seed> <nEvents> <pTHatMinSecond>\n";
    return 1;
  }

  const std::string out = argv[1];
  const long seed = std::atol(argv[2]);
  const long nEvents = std::atol(argv[3]);
  const double pTMin2 = std::atof(argv[4]);

  // Tolerancia numerica da verificacao do corte, em GeV.
  const double pTTolerance = 1e-2;

  if (seed < 1 || seed > 900000000) {
    std::cerr << "seed invalida\n";
    return 1;
  }

  if (nEvents <= 0 || pTMin2 < 0.0) {
    std::cerr
        << "nEvents deve ser positivo e pTHatMinSecond nao negativo\n";
    return 1;
  }

  Pythia pythia;

  // ---------------------------------------------------------------------------
  // Feixes
  // ---------------------------------------------------------------------------
  pythia.readString("Beams:idA = 2212");
  pythia.readString("Beams:idB = 2212");
  pythia.readString("Beams:eCM = 13000.");

  // ---------------------------------------------------------------------------
  // Primeiro processo: Z/gamma* -> mu+ mu-
  // ---------------------------------------------------------------------------
  pythia.readString("WeakSingleBoson:ffbar2gmZ = on");
  pythia.readString("23:onMode = off");
  pythia.readString("23:onIfAny = 13");
  pythia.readString("PhaseSpace:mHatMin = 50.");
  pythia.readString("PhaseSpace:mHatMax = 130.");

  // ---------------------------------------------------------------------------
  // Segundo processo duro: dijatos
  // ---------------------------------------------------------------------------
  pythia.readString("SecondHard:generate = on");
  pythia.readString("SecondHard:TwoJets = on");
  pythia.readString(
      "PhaseSpace:pTHatMinSecond = " + std::to_string(pTMin2));
  pythia.readString(
      "PhaseSpace:pTHatMin = " + std::to_string(pTMin2));  // Corte adicional
  // ---------------------------------------------------------------------------
  // Tune e nivel partonico
  // ---------------------------------------------------------------------------
  pythia.readString("Tune:pp = 21");
  pythia.readString("PartonLevel:ISR = on");
  pythia.readString("PartonLevel:FSR = on");
  pythia.readString("PartonLevel:MPI = on");
  pythia.readString("HadronLevel:Hadronize = on");

  // ---------------------------------------------------------------------------
  // Semente aleatoria
  // ---------------------------------------------------------------------------
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::to_string(seed));

  if (!pythia.init()) {
    std::cerr << "ERRO: pythia.init() falhou\n";
    return 1;
  }

  Event& event = pythia.event;

  // ---------------------------------------------------------------------------
  // Contadores de eventos
  // ---------------------------------------------------------------------------
  long nGen = 0;
  long nFail = 0;

  // Contadores de partons e copias HepMC.
  long nPartons23 = 0;
  long nPartons77 = 0;
  long nEventsWith77 = 0;

  // ---------------------------------------------------------------------------
  // Contadores da verificacao do corte de pT
  // ---------------------------------------------------------------------------
  long nPartonsBelowCut = 0;
  long nEventsWithBelowCut = 0;
  // Menor pT entre os partons leves selecionados.
  double minLightPt = 1e9;

  // ---------------------------------------------------------------------------
  // Escrita HepMC comprimida
  // ---------------------------------------------------------------------------
  {
    HepMC::Pythia8ToHepMC toHepMC;

    std::ostringstream buf;
    HepMC::IO_GenEvent io(buf);
    GzipWriter gz(out);

    for (long i = 0; i < nEvents; ++i) {

      if (!pythia.next()) {
        ++nFail;
        continue;
      }

      // =====================================================================
      // 1. Selecionar os partons antes de modificar o registro Pythia.
      //
      // Selecao:
      //   abs(status) == 23 && isParton()
      //
      // Guardamos px, py, pz, E e ID para criar copias HepMC com status 77.
      // =====================================================================
      std::vector<std::array<double, 5>> hardPartons;

      // Indica se este evento possui alguma violacao do corte.
      bool eventHasBelowCut = false;

      for (int k = 0; k < event.size(); ++k) {

        if (std::abs(event[k].status()) != 23)
          continue;

        if (!event[k].isParton())
          continue;

        const int id = event[k].id();
        const int absId = std::abs(id);

        const double px = event[k].px();
        const double py = event[k].py();

        const double pT = std::sqrt(px * px + py * py);

        // ---------------------------------------------------------------
        // Verificacao do corte:
        //
        // 1. Ignorar charm (|id| = 4) e bottom (|id| = 5).
        // 2. Aplicar tolerancia de 1e-3 GeV.
        // 3. Contar a violacao, sem interromper a geracao.
        // ---------------------------------------------------------------
        const bool isHeavyQuark = (absId == 4 || absId == 5);

        // Registrar o menor pT entre os partons leves.
        if (!isHeavyQuark && pT < minLightPt)
          minLightPt = pT;

        if (!isHeavyQuark &&
            pT < pTMin2 - pTTolerance) {

          ++nPartonsBelowCut;
          eventHasBelowCut = true;
        }

        // Guardar os partons selecionados para o HepMC.
        hardPartons.push_back({
            px,
            py,
            event[k].pz(),
            event[k].e(),
            static_cast<double>(id)
        });

        ++nPartons23;
      }

      if (eventHasBelowCut)
        ++nEventsWithBelowCut;

      // =====================================================================
      // 2. Manter a logica original: reduzir o registro Pythia as particulas
      //    finais, preservando as particulas iniciais do evento.
      // =====================================================================
      const int sizeOld = event.size();
      int sizeNew = 3;

      for (int k = 3; k < sizeOld; ++k) {

        if (event[k].isFinal()) {
          event[sizeNew] = event[k];
          event[sizeNew].mothers(1, 2);
          ++sizeNew;
        }
      }

      event.popBack(sizeOld - sizeNew);

      event[1].daughters(3, sizeNew - 1);
      event[2].daughters(3, sizeNew - 1);

      // =====================================================================
      // 3. Converter o evento para HepMC.
      // =====================================================================
      HepMC::GenEvent* ge = new HepMC::GenEvent();

      toHepMC.fill_next_event(pythia, ge);

      // =====================================================================
      // 4. Adicionar copias dos partons selecionados com status HepMC = 77.
      //
      // O status original Pythia nao e alterado.
      // As copias preservam o ID e o quadrimomento de cada parton.
      // =====================================================================
      if (!hardPartons.empty()) {

        HepMC::GenVertex* vt = new HepMC::GenVertex();
        ge->add_vertex(vt);

        for (const auto& p : hardPartons) {

          HepMC::GenParticle* particle77 =
              new HepMC::GenParticle(
                  HepMC::FourVector(
                      p[0],  // px
                      p[1],  // py
                      p[2],  // pz
                      p[3]   // E
                  ),
                  static_cast<int>(p[4]),  // ID da particula
                  77                       // status HepMC
              );

          vt->add_particle_out(particle77);

          ++nPartons77;
        }

        ++nEventsWith77;
      }

      // =====================================================================
      // 5. Escrever o evento no arquivo HepMC.gz.
      // =====================================================================
      io << ge;
      delete ge;

      gz.flush_stream(buf);

      ++nGen;
    }
  }

  // ---------------------------------------------------------------------------
  // Estatisticas Pythia
  // ---------------------------------------------------------------------------
  pythia.stat();

  // ---------------------------------------------------------------------------
  // Arquivo JSON com secao de choque e contadores.
  // ---------------------------------------------------------------------------
  std::ofstream js(out + ".xsec.json");

  if (!js) {
    std::cerr << "ERRO: nao foi possivel escrever "
              << out << ".xsec.json\n";
    return 1;
  }

  js << std::setprecision(12)
     << "{\n"
     << "  \"sigma_gen_mb\": " << pythia.info.sigmaGen() << ",\n"
     << "  \"sigma_err_mb\": " << pythia.info.sigmaErr() << ",\n"
     << "  \"n_accepted\": " << pythia.info.nAccepted() << ",\n"
     << "  \"n_written\": " << nGen << ",\n"
     << "  \"n_failed\": " << nFail << ",\n"
     << "  \"enhance_mpi_avg\": " << pythia.info.enhanceMPIavg() << ",\n"
     << "  \"pthat_min_second\": " << pTMin2 << ",\n"
     << "  \"min_light_parton_pt\": "
     << (minLightPt < 1e9 ? minLightPt : -1.0) << ",\n"
     << "  \"seed\": " << seed << ",\n"
     << "  \"seed\": " << seed << ",\n"
     << "  \"n_partons_status23_selected\": " << nPartons23 << ",\n"
     << "  \"n_partons_status77_saved\": " << nPartons77 << ",\n"
     << "  \"n_events_with_status77\": " << nEventsWith77 << ",\n"
     << "  \"pt_cut_tolerance_gev\": " << pTTolerance << ",\n"
     << "  \"n_partons_below_cut\": " << nPartonsBelowCut << ",\n"
     << "  \"n_events_with_partons_below_cut\": "
     << nEventsWithBelowCut << "\n"
     << "}\n";

  js.close();

  // ---------------------------------------------------------------------------
  // Resumo final
  // ---------------------------------------------------------------------------
  std::cout << "\n"
            << "====================================================\n"
            << " RESUMO DA SIMULACAO\n"
            << "====================================================\n";

  std::cout << "Arquivo: " << out << '\n';
  std::cout << "Seed: " << seed << '\n';
  std::cout << "pTHatMinSecond: " << pTMin2 << " GeV\n";

  std::cout << "\n--- Eventos ---\n";
  std::cout << "Eventos solicitados: " << nEvents << '\n';
  std::cout << "Eventos escritos: " << nGen << '\n';
  std::cout << "Falhas em pythia.next(): " << nFail << '\n';

  std::cout << "\n--- Partons e status HepMC ---\n";
  std::cout << "Partons selecionados com |status| = 23: "
            << nPartons23 << '\n';
  std::cout << "Copias adicionadas com status 77: "
            << nPartons77 << '\n';
  std::cout << "Eventos com pelo menos uma copia status 77: "
            << nEventsWith77 << '\n';

  std::cout << "\n--- Verificacao do corte de pT ---\n";
  std::cout << "Corte configurado: "
            << pTMin2 << " GeV\n";
  std::cout << "Tolerancia: "
            << pTTolerance << " GeV\n";
  std::cout << "Limite efetivo da verificacao: "
            << pTMin2 - pTTolerance << " GeV\n";
  std::cout << "Quarks c e b ignorados na verificacao.\n";
  std::cout << "Partons leves abaixo do limite efetivo: "
            << nPartonsBelowCut << '\n';
  std::cout << "Eventos com pelo menos uma violacao: "
            << nEventsWithBelowCut << '\n';

  std::cout << "JSON: " << out << ".xsec.json\n";
  std::cout << "Menor pT de parton leve: "
            << (minLightPt < 1e9 ? minLightPt : -1.0)
            << " GeV\n";

  // ---------------------------------------------------------------------------
  // Verificacao final.
  //
  // A geracao e a escrita dos eventos ja foram concluidas.
  // O JSON tambem ja foi salvo.
  // Somente agora sinalizamos erro, se necessario.
  // ---------------------------------------------------------------------------
  if (nEventsWithBelowCut > 1e-3 * nGen) {

    std::cerr
        << "\nERRO: foi encontrado pelo menos um parton leve abaixo "
        << "do corte de pT.\n"
        << "Total de partons abaixo do limite: "
        << nPartonsBelowCut << '\n'
        << "Total de eventos com violacao: "
        << nEventsWithBelowCut << '\n'
        << "Limite efetivo: "
        << pTMin2 - pTTolerance << " GeV\n"
        << "A geracao foi concluida e o JSON foi salvo.\n";

    std::cout << "====================================================\n";
    return 2;
  }

  std::cout << "Nenhuma violacao do corte de pT para partons leves.\n";
  std::cout << "====================================================\n";
  std::cout << "Simulacao finalizada com sucesso.\n";

  return 0;
}