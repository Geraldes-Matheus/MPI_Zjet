# Questões em Aberto — `MPI_Zjet`

Lista estruturada das decisões pendentes, propostas não aprovadas, problemas técnicos e hipóteses a testar (com separação estrita entre **fato observado** e **hipótese**, e citação dos arquivos de sustentação):

1. **Produção `HardQCD` em CMS CP5 (`gen_j_hardqcd.cc` — proposta pendente de aprovação):**
   - `shower_minnlo_cp5_hepmc.cc` gera $Z$+jatos com **CMS CP5** (`Tune:pp=14`, `NNPDF31_nnlo_as_0118`), enquanto `gen_j_hardqcd.cc` ainda usa **ATLAS A14** (`Tune:pp=21`).
   - *A decidir:* aprovar a geração de `HardQCD` em **CMS CP5** nos dois modos distintos — **`MPI OFF`** (pool de parceiros independentes para o template `MIX`) e **`MPI ON`** (estudos de seção de choque: $\sigma_{\mathrm{jet}}$ da Eq. 5 PRL e $\sigma_B = \sigma_{2j}$ da *pocket formula*)?

2. **Escolha do Ingrediente `Z-only` no Event Mixing CP5 (duas alternativas; NENHUMA aprovada pelo usuário):**
   - *Alternativa A (baseline operacional recomendado pelo QA):* `Z-only LO CP5` (`gen_z.cc` migrado para CMS CP5 + escrita de `.xsec.json`, pesos positivos $w_Z=1$).
   - *Alternativa B (alternativa para estudo sistemático):* `Zj MiNNLO OFF CP5` com veto de jatos como `--z-file` (mesmo espectro resumido de $p_T^Z$ e recuo sub-limiar do template `OFF`, exigindo suporte a pesos negativos em `val_mixcheck_worker.py`/`val_merge.py` e `z_weight_sum2`/`n_eff_z` em `.mix.json`).

3. **Especificação e Implementação da Guarda `DECISION-007` (`|w| > 10^7`) nos Workers:**
   - `DECISION-007` está **aprovada** em `DECISIONS.md`, mas **ainda não implementada** em nenhum worker de `analysis/`. Nos `21M ON + 21M OFF` (`21M` LHE) produzidos até `22/12/2026` (Lotes 1 e 2), foram identificados **4 spikes**: **`p50`** ($w = 1.41 \times 10^{17}$, Lote 1), **`p251`**, **`p521`** e **`p894`** (Lote 2), cada um afetando tanto `mpion` quanto `mpioff` do respectivo `GLOBAL_ID`.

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

7. **Truth-Tagging (`status=77`) e Submissão do Lote 3 (`batch3=1`, `19M ON + 19M OFF`):**
   - Decidir se `verify_truth.py` será adaptado para pesos NLO + subamostra `status=77`, ou mantido restrito ao LO.
   - Com Lote 1 (`2M ON + 2M OFF`) e Lote 2 (`19M ON + 19M OFF`) concluídos (acumulado **`21M ON + 21M OFF`** reportado em `22/12/2026`), decidir o momento de submissão do **Lote 3 (`batch3=1`, `p1050..p1999`, `19M` LHE $\to$ `19M ON + 19M OFF`)** para completar a meta de **`40M ON + 40M OFF`**, e a atualização dos documentos originais do Git (`UPDATES.txt`, `PROJECT_STATUS.md`, `DECISIONS.md`).

8. **Gate `lxplus` (Níveis 6–9 de `tests/TEST_REPORT.md`) e Dados Reais CMS (Run 2017H / DAS):**
   - Concluir Níveis 6–9 no `lxplus` (`powheg_hooks_validation`, regressão numérica contra `analysis/MC/` e `analysis/mix/`, piloto Condor de `job_package.tar.gz`, e campos `"A CONFIRMAR"` das campanhas históricas pré-CP5 `campaign_001..005`) antes de qualquer arquivamento em `legacy/`.
   - Confirmar antes de migrar código para `analysis/data_das/`: Primary Dataset efetivo (`/DoubleMuon/Run2017H-17Nov2017-v2/MINIAOD` em `data/README.md` vs `/SingleMuon/Run2017H-09Aug2019_UL2017_LowPU-v1/MINIAOD` + `/HighEGJet` + `/LowEGJet` no Summer Student Report), triggers HLT, Golden JSON, luminosidade (`219.04 /pb`) e remoção de overlap (`docs/datasets_eos.md`, `analysis/data_das/README.md`).
   - Pendências pontuais: integrar `step0_GEN_seeded_cfg.py` em `run_sim.sh`, padronizar `mllmin=50` vs `Zj_mll60_120_13TeV_prd.input`, limpar `notebooks/Untitled*.ipynb` e corrigir referências menores nos docs originais.
