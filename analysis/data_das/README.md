# Análise em Dados Reais do CMS — DasAnalysisSystem (`data_das/`)

Este diretório é reservado para a integração dos scripts C++ e shell da análise em dados reais do CMS usando o framework modular **DasAnalysisSystem (DAS)** (`gitlab.cern.ch/cms-analysis/general/DasAnalysisSystem`), dando continuidade ao trabalho do **CERN Summer Student 2025**.

> **Status científico:** O fluxo abaixo foi **demonstrado qualitativamente** no relatório de Summer Student (12 set 2025). A **medição quantitativa** (template fit de $f_{\rm DPS}$, extração de $\sigma_{\rm eff}$ e avaliação de sistemáticas experimentais) permanece **pendente**.

---

## 1. Fluxo Modular no DAS (Apêndice A do Relatório de 2025)

### A. Preparação da Amostra Dimúon ($Z \to \mu^+\mu^-$)
1. `mergeNtuples`: mescla os arquivos ROOT de entrada.
2. `applyRochesterCorr`: calibração do momento dos múons (`RoccoR2017UL.txt`).
3. `applyNormFactor`: normalização pela luminosidade integrada ($L = 219.04\text{ pb}^{-1}$ reportada no Summer Student).
4. `applyMuonSelection` + `applyDPSskim` (`CleanJets`): reconstrução, ID, isolamento e veto de jatos ($p_T^{\rm jet} > 20$ GeV).
5. `applyTFormula` (`@muonTrigger.Bit[2] == 1`) + `applyDPSskim` (`Muoncut`, `Zcut`).
6. `applyPVshift`: correção de vértice primário (estendida para múons).

### B. Preparação da Amostra Dijet (Event Mixing)
1. `mergeNtuples` + `applyJEScorrections` (`Summer20UL17_RunH_V5_DATA_AK4PFchs.json`).
2. `getTriggerCurves` + `hadd` + `getTriggerTurnons` + `applyDataNormalisation`.
3. `applyPVshift` nos jatos.
4. `hadd` (`LowEGJet` + `HighEGJet`) + `applyTFormula` (veto de múons: `@recMuons.size() == 0 || @recMuons.at(0).CorrPt() < 20`).

### C. Event Mixing e Extração de Observáveis
1. `applyEventMixing`: mistura dimúon (com veto de jatos) + dijet (com veto de múons) formando o template sintético de DPS.
2. `getDPSobservable`: executável desenvolvido do zero para produzir os histogramas ROOT de $\Delta p_T^{\rm rel}(j_1, j_2)$, $\Delta S(Z, \text{dijet})$, $\langle p_T^{j1}\rangle$ vs $p_T^Z$, $\langle n(p_{tj,\min})\rangle$ e $\Delta\phi(j_1, j_2)$.

---

## 2. A CONFIRMAR ANTES DE PRODUÇÃO EM DADOS

Antes de migrar qualquer código para produção em dados reais ou citar parâmetros na dissertação, confirmar explicitamente:
- **Primary Dataset efetivo:** O relatório de Summer Student cita `/SingleMuon/Run2017H-09Aug2019_UL2017_LowPU-v1/MINIAOD` + `/HighEGJet` e `/LowEGJet`, enquanto `data/README.md` lista `/DoubleMuon/Run2017H-17Nov2017-v2/MINIAOD`. Confirmar qual dataset foi efetivamente processado nas ntuples.
- **Triggers exatos:** Confirmar bits/nomes HLT usados para múons (`@muonTrigger.Bit[2]`) e para `LowEGJet`/`HighEGJet`.
- **Certificação de dados:** Confirmar Golden JSON, lista de runs e lumisections selecionadas (e valor exato da luminosidade integrada).
- **Sobreposição e duplicação:** Confirmar como foi tratada eventual sobreposição entre `LowEGJet` e `HighEGJet` e entre `SingleMuon` e `EGJet`.
