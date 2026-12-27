// =============================================================================
// gen_zj_truth.cc  (substitui gen_zj_sps_cms.cc)
//
// Z->mumu + jatos, MPI ON, mesma selecao do ana_onoffmix_worker_v2.py.
// NAO escreve HepMC: escreve <out>.cat.txt (so' eventos com >=2 jatos) e <out>.truth.json
// (contadores de Z por regiao de pT(Z), incluindo os eventos com 0 e 1 jato).
// A categoria (SPS / DPS) e' decidida OFFLINE em truth_to_npz.py (limiar --fthr),
// a partir das fracoes gravadas, usando SO' os 2 jatos lideres.
//
// Colunas: ptz  njets  frac1  frac2  dptrel  ds  dphijj
//   frac_k = soma pT dos partons de MPI (|status| 33,34) a dR<0.5 do jato k / pT do jato k
//
// Uso: ./gen_zj_truth <out_prefix> <seed> <nEvents>
// Compilar como os outros (pythia8-config + fastjet-config --cxxflags --libs).
// =============================================================================
#include "Pythia8/Pythia.h"
#include "fastjet/PseudoJet.hh"
#include "fastjet/ClusterSequence.hh"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace Pythia8;

static bool isChargedStable(int pid) {
  int a = std::abs(pid);
  return a == 11 || a == 13 || a == 211 || a == 321 || a == 2212 ||
         a == 3222 || a == 3112 || a == 3312 || a == 3334;
}

struct Jet { double pt, eta, phi, px, py; };

int main(int argc, char* argv[]) {
  if (argc != 4) {
    std::cerr << "Uso: " << argv[0] << " <out_prefix> <seed> <nEvents>\n";
    return 1;
  }
  std::string out = argv[1];
  long seed = std::atol(argv[2]);
  long nEvents = std::atol(argv[3]);
  if (seed < 1 || seed > 900000000) { std::cerr << "seed invalida\n"; return 1; }

  Pythia pythia;
  pythia.readString("Beams:idA = 2212");
  pythia.readString("Beams:idB = 2212");
  pythia.readString("Beams:eCM = 13000.");
  pythia.readString("WeakSingleBoson:ffbar2gmZ = on");
  pythia.readString("23:onMode = off");
  pythia.readString("23:onIfAny = 13");
  pythia.readString("PhaseSpace:mHatMin = 50.");
  pythia.readString("PhaseSpace:mHatMax = 130.");
  pythia.readString("Tune:pp = 21");
  pythia.readString("PartonLevel:ISR = on");
  pythia.readString("PartonLevel:FSR = on");
  pythia.readString("PartonLevel:MPI = on");
  pythia.readString("HadronLevel:Hadronize = on");
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::to_string(seed));
  if (!pythia.init()) { std::cerr << "ERRO: init\n"; return 1; }
  Event& event = pythia.event;

  const char* cutNames[5] = {"incl", "cz20", "cz10", "cz5", "cz2"};
  const double cuts[5] = {1e30, 20., 10., 5., 2.};
  long nZ[5] = {0, 0, 0, 0, 0}, n0[5] = {0, 0, 0, 0, 0}, n1[5] = {0, 0, 0, 0, 0};

  std::ofstream cat(out + ".cat.txt");
  cat << std::setprecision(8) << "# ptz njets frac1 frac2 dptrel ds dphijj\n";
  fastjet::JetDefinition jd(fastjet::antikt_algorithm, 0.5);

  for (long iEv = 0; iEv < nEvents; ++iEv) {
    if (!pythia.next()) continue;

    // ---- Z: exatamente 2 muons finais pT>20, |eta|<2.5, carga oposta, 60<=m<=120
    std::vector<int> mu;
    for (int i = 0; i < event.size(); ++i) {
      if (!event[i].isFinal() || event[i].idAbs() != 13) continue;
      if (event[i].pT() <= 20. || std::fabs(event[i].eta()) >= 2.5) continue;
      mu.push_back(i);
    }
    if (mu.size() != 2 || event[mu[0]].id() + event[mu[1]].id() != 0) continue;
    Vec4 pZ = event[mu[0]].p() + event[mu[1]].p();
    double m = pZ.mCalc();
    if (m < 60. || m > 120.) continue;
    double ptz = pZ.pT();

    // ---- jatos de carregados estaveis (sem os 2 muons do Z)
    std::vector<fastjet::PseudoJet> ch;
    for (int i = 0; i < event.size(); ++i) {
      if (!event[i].isFinal() || !isChargedStable(event[i].id())) continue;
      if (i == mu[0] || i == mu[1]) continue;
      ch.push_back(fastjet::PseudoJet(event[i].px(), event[i].py(), event[i].pz(), event[i].e()));
    }
    std::vector<Jet> jets;
    if (!ch.empty()) {
      fastjet::ClusterSequence cs(ch, jd);
      std::vector<fastjet::PseudoJet> all = fastjet::sorted_by_pt(cs.inclusive_jets(20.));
      for (auto& j : all)
        if (std::fabs(j.eta()) < 2.0) jets.push_back({j.pt(), j.eta(), j.phi(), j.px(), j.py()});
    }
    int nj = jets.size();
    for (int c = 0; c < 5; ++c)
      if (ptz < cuts[c]) { ++nZ[c]; if (nj == 0) ++n0[c]; if (nj == 1) ++n1[c]; }
    if (nj < 2) continue;

    // ---- partons de MPI (saida do 2->2 secundario). status 33 = outgoing; 34 so' com rescattering.
    //      CONFIRA no manual; o sinal do status e' negativo apos showers/hadronizacao -> |status|.
    std::vector<Vec4> mpi;
    for (int i = 0; i < event.size(); ++i) {
      int st = std::abs(event[i].status());
      if ((st == 33 || st == 34) && event[i].isParton() && event[i].pT() > 1e-6) mpi.push_back(event[i].p());
    }
    double frac[2] = {0., 0.};
    for (int k = 0; k < 2; ++k) {                  // SO' os 2 lideres (os mesmos da analise)
      double s = 0.;
      for (auto& p : mpi) {
        double dphi = std::fabs(std::remainder(jets[k].phi - p.phi(), 2. * M_PI));
        double deta = jets[k].eta - p.eta();
        if (std::sqrt(dphi * dphi + deta * deta) < 0.5) s += p.pT();
      }
      frac[k] = s / jets[k].pt;
    }
    double sx = jets[0].px + jets[1].px, sy = jets[0].py + jets[1].py;
    double ptjj = std::sqrt(sx * sx + sy * sy);
    double dptrel = ptjj / (jets[0].pt + jets[1].pt);
    double dphijj = std::fabs(std::remainder(jets[0].phi - jets[1].phi, 2. * M_PI));
    double ds = -1.;
    if (ptz * ptjj > 1e-9) {
      double cosd = (pZ.px() * sx + pZ.py() * sy) / (ptz * ptjj);
      ds = std::acos(std::max(-1., std::min(1., cosd)));
    }
    cat << ptz << " " << nj << " " << frac[0] << " " << frac[1] << " "
        << dptrel << " " << ds << " " << dphijj << "\n";
  }
  cat.close();
  pythia.stat();

  std::ofstream js(out + ".truth.json");
  js << "{\n  \"cuts\": [";
  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << "\"" << cutNames[c] << "\"";
  js << "],\n  \"nz\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << nZ[c];
  js << "],\n  \"n0\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << n0[c];
  js << "],\n  \"n1\": [";  for (int c = 0; c < 5; ++c) js << (c ? ", " : "") << n1[c];
  js << "],\n  \"seed\": " << seed << "\n}\n";
  return 0;
}
