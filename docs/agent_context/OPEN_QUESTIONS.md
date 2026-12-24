# Questões em Aberto — `MPI_Zjet`

Lista estruturada das decisões pendentes, propostas não aprovadas, problemas técnicos e hipóteses a testar (com separação estrita entre **fato observado** e **hipótese**, e citação dos arquivos de sustentação):

1. **Amostra de $\sigma_{\mathrm{jet}}$ na Eq. (5) (`HardQCD MPI=on` vs `MPI=off`):**
   - `campaign_006` usou `HardQCD MPI=off` para $\sigma_{\mathrm{jet}}$; `submit_gen_j_hardqcd_cp5.sub` agora suporta `mpion=1` para testar a mudança em $\sigma_{\mathrm{eff}}(p_{T,j}^{\min})$ com `MPI=on` (como no PRL) e investigar a dependência com $p_{T,j}^{\min}$ (rejeição da hipótese constante via GLS / *Peelle's Pertinent Puzzle*).

2. **Pré-filtro do Event Mixing (`R=0.4` full > 12 vs `R=0.5` chg >= 20) e Jackknife do `MIX`:**
   - `check_prefilter_efficiency.py` criado para medir o viés exato do pré-filtro `12/2`; `submit_validation.sub` atualizado com `prefilt=1` (suportando pesos negativos NLO) para revalidar a amostra pré-filtrada; `extra_mix=1` preparado para elevar os `10` jobs MIX para `35–40` e ativar o *jackknife* completo em `cz2` no `fit_fdps.py`.

3. **Guarda `DECISION-007` (`|w| > 10^7`) — IMPLEMENTADA (`update015`):**
   - Implementada via `read_event_weight` em `analysis/common/io/hepmc.py` nos 8 workers de análise (36 ocorrências filtradas nos 40M MiNNLO CP5 across 3 pipelines).

4. **Estudo da Estrutura Estatística Pareada `ON/OFF` por `GLOBAL_ID`:**
   - Na Opção A (`run_minnlo_pythia_cp5.sh`), `ON` e `OFF` compartilham o **mesmo LHE** por `GLOBAL_ID`, gerando uma estrutura estatística pareada. A covariância entre `ON` e `OFF` **precisa ser quantificada** por observável (sem assumir $\mathrm{Cov}(\text{ON}, \text{OFF}) > 0$ garantida para todos os observáveis), e deve ser **estudado** o uso de bootstrap/jackknife pareado por `GLOBAL_ID` (hoje `bootstrap.py`, `fit_fdps.py` e `extract_sigma_eff.py` tratam `ON` e `OFF` como independentes).

5. **Correções de Normalização, Pesos Negativos, Geometria e Paths Legados:**
   - *Normalização:* corrigir `ana_zjets_PRL_merge_mix.py:132-133, 186` (`sum(w_par)` $\to$ `z_weight_sum` do `.mix.json`); adicionar `.xsec.json` em `gen_z.cc`; remover `"seed"` duplicado em `gen_zj_secondhard.cc:362-363`.
   - *Pesos negativos:* revisar fallback multinomial $J < 3\,\mathrm{dim}$ em `fit_fdps.py:74-77`, truncamento de variância na Fig. 2 em `prl_stats_utils.py:35-42`, `w <= 0` em `val_mixcheck_worker.py:85` e ausência total de pesos em `verify_truth.py`.
   - *Geometria/seleção:* decidir alinhamento entre o veto do mixer (`R=0.4` full-particle hardcoded em `val_*.py`, `MIX_PTZMAX=45`) e as análises (`R=0.5` charged-only em `dps_template_fit`/`prd_observables`, `R=0.4` charged-only em `sigma_eff_prl`, e `pj_all` full-particle + `rho` nas Figs. 2–4 vs charged-only na Fig. 5 em `prl_observables`).
   - *Paths legados:* atualizar os **7 arquivos `.sub` migrados** em `analysis/*/condor/` que ainda apontam para `$(PROJECT_BASE)/analysis/{mix,MC}/...`.

6. **Tensão de Closure no `dps_template_fit` (Hipóteses em Aberto — NÃO Conclusões Físicas):**
   - *Fato observado nas campanhas históricas pré-CP5:* em `campaign_004`, os 6 `WARN` de sobreposição conjunta ocorrem apenas em `all`/`ptz45` ($15 < p_T^Z < 45\text{ GeV}$), com `PASS` conjunto em `ptz15` e `ptz10` (`VAL_summary.txt:137-164`); contudo, em `campaign_003`/`005`, `fit_v3` apresenta $\chi^2/\mathrm{ndof} \gg 1$ em `cz20`/`cz10`/`cz5` (`dptrel`, `dphijj`).
   - *Hipóteses a testar (nenhuma comprovada ainda):* **(H1)** presença de topologias `cat1` ($1j_{\text{ME/ISR}} + 1j_{\text{MPI}}$) e/ou promoção por UE (`cat0 - off`) em `ON - OFF` fora de `cz2`; **(H2)** efeito instrumental de assimetria de veto/cone/constituintes entre mixer e análise.

7. **Ponte com Dados Reais CMS (Run 2017H Low-PU) via CMSSW FullSim + DAS:**
   - Campanha de nível de partícula concluída (`campaign_006`); próximo grande marco é adaptar `cmssw_simulation/` (`step0_GEN_seeded_cfg.py` + filtro $Z\to\mu^+\mu^-$ + preservação de pesos NLO + `el7`) e integrar com o fluxo DAS do Summer Student.

8. **Gate `lxplus` (Níveis 6–9 de `tests/TEST_REPORT.md`) e Dados Reais CMS (Run 2017H / DAS):**
   - Concluir Níveis 6–9 no `lxplus` (`powheg_hooks_validation`, regressão numérica contra `analysis/MC/` e `analysis/mix/`, piloto Condor de `job_package.tar.gz`, e campos `"A CONFIRMAR"` das campanhas históricas pré-CP5 `campaign_001..005`) antes de qualquer arquivamento em `legacy/`.
   - Confirmar antes de migrar código para `analysis/data_das/`: Primary Dataset efetivo (`/DoubleMuon/Run2017H-17Nov2017-v2/MINIAOD` em `data/README.md` vs `/SingleMuon/Run2017H-09Aug2019_UL2017_LowPU-v1/MINIAOD` + `/HighEGJet` + `/LowEGJet` no Summer Student Report), triggers HLT, Golden JSON, luminosidade (`219.04 /pb`) e remoção de overlap (`docs/datasets_eos.md`, `analysis/data_das/README.md`).
   - Pendências pontuais: integrar `step0_GEN_seeded_cfg.py` em `run_sim.sh`, padronizar `mllmin=50` vs `Zj_mll60_120_13TeV_prd.input`, limpar `notebooks/Untitled*.ipynb` e corrigir referências menores nos docs originais.
