// -*- C++ -*-
#include "Rivet/Analysis.hh"
#include "Rivet/Projections/ChargedFinalState.hh"
#include "Rivet/Projections/PromptFinalState.hh"
#include "fastjet/ClusterSequence.hh"

namespace Rivet {

  class MyZJetsAnalysis : public Analysis {
  public:

    RIVET_DEFAULT_ANALYSIS_CTOR(MyZJetsAnalysis);

    void init() {
      // Projeção: muons prompt (pT>20, |eta|<2.5)
      PromptFinalState muon_fs(Cuts::abspid == PID::MUON && Cuts::pT > 20*GeV && Cuts::abseta < 2.5);
      declare(muon_fs, "Muons");

      // Projeção: partículas carregadas estáveis com |eta|<2 (para os jatos)
      ChargedFinalState cfs(Cuts::abseta < 2.0);
      declare(cfs, "ChargedFS");

      // Histogramas (mesmos nomes)
      book(_h_inc_multi , "inc_multiplicity", 6, -0.5, 5.5);
      book(_h_inc_dpt    , "inc_delta_pt_rel", 10, 0.0, 1.0);
      book(_h_inc_ds     , "inc_delta_S"     , 10, 0.0, M_PI);
      book(_h_enh_multi , "enh_multiplicity", 6, -0.5, 5.5);
      book(_h_enh_dpt    , "enh_delta_pt_rel", 10, 0.0, 1.0);
      book(_h_enh_ds     , "enh_delta_S"     , 10, 0.0, M_PI);
    }

    void analyze(const Event& event) {
      // ---- Peso (suporta NLO com pesos negativos) ----
      double weight = 1.0;
      const std::valarray<double>& w = event.weights();
      if (w.size() > 0) weight = w[0];

      // ---- 1. Seleção dos dois muons de carga oposta ----
      const Particles& muons = apply<PromptFinalState>(event, "Muons").particles();
      if (muons.size() < 2) vetoEvent;

      Particle muplus, muminus;
      bool found = false;
      for (size_t i = 0; i < muons.size(); ++i) {
        for (size_t j = i+1; j < muons.size(); ++j) {
          if (muons[i].pid() + muons[j].pid() == 0) {  // cargas opostas
            if (!found || (muons[i].pt() + muons[j].pt() > muplus.pt() + muminus.pt())) {
              muplus  = (muons[i].pid() > 0) ? muons[i] : muons[j];
              muminus = (muons[i].pid() < 0) ? muons[i] : muons[j];
              found = true;
            }
          }
        }
      }
      if (!found) vetoEvent;

      FourMomentum pZ = muplus.momentum() + muminus.momentum();
      if (pZ.mass() < 60*GeV || pZ.mass() > 120*GeV) vetoEvent;

      // ---- 2. Coletar partículas carregadas (|eta|<2) exceto os dois muons do Z ----
      const Particles& all_charged = apply<ChargedFinalState>(event, "ChargedFS").particles();
      vector<fastjet::PseudoJet> fj_inputs;
      for (const Particle& p : all_charged) {
        // Pula os dois muons que formaram o Z
        if (p.pid() == muplus.pid() && deltaR(p.momentum(), muplus.momentum()) < 1e-5) continue;
        if (p.pid() == muminus.pid() && deltaR(p.momentum(), muminus.momentum()) < 1e-5) continue;
        // Converte para PseudoJet do FastJet
        fj_inputs.push_back( fastjet::PseudoJet(p.px(), p.py(), p.pz(), p.E()) );
      }

      if (fj_inputs.empty()) vetoEvent;

      // ---- 3. Clusterização anti-kt R=0.5 usando FastJet diretamente ----
      fastjet::JetDefinition jet_def(fastjet::antikt_algorithm, 0.5);
      fastjet::ClusterSequence cs(fj_inputs, jet_def);
      vector<fastjet::PseudoJet> jets = cs.inclusive_jets(20.0*GeV); // pT mínimo 20 GeV

      // Aplica corte |eta| < 2.0
      vector<fastjet::PseudoJet> selected_jets;
      for (const auto& j : jets) {
        if (abs(j.eta()) < 2.0) selected_jets.push_back(j);
      }
      // Ordena por pT decrescente
      std::sort(selected_jets.begin(), selected_jets.end(),
                [](const fastjet::PseudoJet& a, const fastjet::PseudoJet& b) { return a.pt() > b.pt(); });

      size_t njets = selected_jets.size();

      // ---- 4. Observáveis (se houver pelo menos 2 jatos) ----
      double dpt_rel = -1.0;
      double delta_S = -1.0;
      if (njets >= 2) {
        const fastjet::PseudoJet& j1 = selected_jets[0];
        const fastjet::PseudoJet& j2 = selected_jets[1];

        double sum_pt = j1.pt() + j2.pt();
        double vec_sum_pt = sqrt( (j1.px()+j2.px())*(j1.px()+j2.px()) +
                                  (j1.py()+j2.py())*(j1.py()+j2.py()) );
        if (sum_pt > 0) dpt_rel = vec_sum_pt / sum_pt;

        // Delta S (ângulo no plano transverso entre Z e dijet)
        double dijet_px = j1.px() + j2.px();
        double dijet_py = j1.py() + j2.py();
        double dijet_pt = sqrt(dijet_px*dijet_px + dijet_py*dijet_py);
        double dot = pZ.px()*dijet_px + pZ.py()*dijet_py;
        double mag = pZ.pt() * dijet_pt;
        if (mag > 1e-6) {
          double cos_phi = dot / mag;
          delta_S = acos( min(1.0, max(-1.0, cos_phi)) );
        }
      }

      // ---- 5. Preencher histogramas (inclusive) ----
      _h_inc_multi->fill(njets, weight);
      if (dpt_rel >= 0) _h_inc_dpt->fill(dpt_rel, weight);
      if (delta_S >= 0) _h_inc_ds->fill(delta_S, weight);

      // ---- 6. Região enhance (pT(Z) < 10 GeV) ----
      if (pZ.pt() < 10*GeV) {
        _h_enh_multi->fill(njets, weight);
        if (dpt_rel >= 0) _h_enh_dpt->fill(dpt_rel, weight);
        if (delta_S >= 0) _h_enh_ds->fill(delta_S, weight);
      }
    }

    void finalize() {
      double norm = (sumOfWeights() != 0) ? 1.0 / sumOfWeights() : 1.0;
      scale(_h_inc_multi, norm);
      scale(_h_inc_dpt, norm);
      scale(_h_inc_ds, norm);
      scale(_h_enh_multi, norm);
      scale(_h_enh_dpt, norm);
      scale(_h_enh_ds, norm);
    }

  private:
    Histo1DPtr _h_inc_multi, _h_inc_dpt, _h_inc_ds;
    Histo1DPtr _h_enh_multi, _h_enh_dpt, _h_enh_ds;
  };

  RIVET_DECLARE_PLUGIN(MyZJetsAnalysis);
}