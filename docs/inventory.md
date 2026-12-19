# Inventário Científico e Técnico — `MPI_Zjet`

Última atualização: 2026-12-18  
Este inventário mapeia **todos os arquivos** atuais do repositório `MPI_Zjet/`, classificando cada item pelo seu **papel científico e dependências reais** (e não apenas pela data ou nome da pasta):

- **`principal`**: código/configuração usado para produzir os resultados centrais da dissertação.
- **`validacao`**: ferramentas que verificam consistência física, estatística, fechamento ou integridade de dados.
- **`experimental`**: estudos exploratórios em andamento (ML/DNN, testes de *second scatter*, Rivet).
- **`legado`**: implementações antigas substituídas, que serão preservadas em `legacy/` com documentação de substituição.

> **Nota:** Nenhum arquivo foi movido ou removido na Etapa 1. A coluna **Destino proposto** registra o plano para a Etapa 2 (migração incremental por pipeline).

---

## 1. `analysis/MC/`

### 1.1 `analysis/MC/src/fit_prd/`
| Arquivo | Função | Dependências (quem usa / o que importa) | Resultados produzidos | Status | Destino proposto |
|---|---|---|---|---|---|
| `analysis/MC/src/fit_prd/onoff_common.py` | Configuração compartilhada e acumulador `Acc` (`CUTS`, `OBS`, `SELS`, `EDGES`, `THR`, `h_*`, `nja_*`). | Importado por `ana_onoffmix_worker_v2.py`, `ana_onoffmix_merge_v2.py`, `fit_fdps.py`, `sps_to_npz.py` (cópia idêntica em `mc_generation/test/`). | Arrays padronizados em `.npz`. | `principal` | `analysis/common/` (após confirmar interface única) |
| `analysis/MC/src/fit_prd/ana_onoffmix_worker_v2.py` | Worker Z->mumu + jatos carregados ($R=0.5, |\eta|<2$, `ge2` e `eq2`, `nja_*`) para `on`/`off`/`mix`. | Executado por `run_onoffmix.sh`; importa `onoff_common`, `pyhepmc`, `fastjet`; lê `.mix.json`. | `partial_onoffmix_<label>_<tag>.npz`. | `principal` | `analysis/dps_template_fit/src/` |
| `analysis/MC/src/fit_prd/ana_onoffmix_merge_v2.py` | Empilha `.npz` por job preservando eixo `(J, ...)` para jackknife; calcula `nz0_<cut>` no `mix`. | Lê saída de `ana_onoffmix_worker_v2.py`; importa `onoff_common`. | `merged_v2.npz`. | `principal` | `analysis/dps_template_fit/src/` |
| `analysis/MC/src/fit_prd/fit_fdps.py` | Ajuste `fit_fdps_v3` (integral, `rate_fit` GLS, `shape_fit` conjunto + jackknife e fechamento com `dpstruth`). | Lê `merged_v2.npz`; importa `onoff_common`, `scipy`. | `fit_v3_results_<cut>_<sel>.json` e `fit_v3_<cut>_<sel>.png` (`results/figures/sigma_eff_prd/`). | `principal` (em revisão) | `analysis/dps_template_fit/src/` |
| `analysis/MC/src/fit_prd/extract_sigma_eff.py` | Calcula $\sigma_{\rm eff} = (R/f_{\rm DPS})\sigma_B$ usando `merged_v2.npz`, JSON do `fit_fdps.py` e `partial_sjet_*.npz`. | Lê JSON do `fit_fdps.py`, `merged_v2.npz`, `partial_sjet` (hoje apontando para `analysis/mix/output/partial_sjet`) e `.xsec.json`. | Impresso em stdout (valor de $\sigma_{\rm eff}$). | `principal` (em revisão: mismatch `eq2`/`ge2` e erro) | `analysis/dps_template_fit/src/` |
| `analysis/MC/src/fit_prd/extract_sigma_2j.py` | Calcula $\sigma_{2j}(p_{T,\min})$ inclusivo (`E2`) e exclusivo (`E2_excl`) a partir de `partial_sjet_*.npz` + `.xsec.json`. | Lê `partial_sjet_*.npz` e HardQCD `.xsec.json`. | Impresso em stdout. | `validacao` / auxiliar | `analysis/dps_template_fit/src/` |
| `analysis/MC/src/fit_prd/run_onoffmix.sh` | Wrapper Condor para `ana_onoffmix_worker_v2.py`. | Chamado por `submit_onoffmix.sub`. | Copia `partial_onoffmix_*.npz` para AFS. | `principal` | `analysis/dps_template_fit/scripts/` |
| `analysis/MC/src/fit_prd/submit_onoffmix.sub` | Submissão HTCondor para `run_onoffmix.sh`. | Submete `run_onoffmix.sh`. | Jobs Condor. | `principal` | `analysis/dps_template_fit/condor/` |

### 1.2 `analysis/MC/src/sigma_eff_prl/`
| Arquivo | Função | Dependências (quem usa / o que importa) | Resultados produzidos | Status | Destino proposto |
|---|---|---|---|---|---|
| `analysis/MC/src/sigma_eff_prl/jets_area.py` | Subtração de área FastJet (`active_area_explicit_ghosts`, `JetMedianBackgroundEstimator` $k_T$ $R=0.4$). | Importado por `ana_sigma_eff_worker.py` e `sigma_jet_worker.py`. | Vetores `pt`, `rap/eta` subtraídos. | `principal` | `analysis/common/physics/jets.py` |
| `analysis/MC/src/sigma_eff_prl/ana_sigma_eff_worker.py` | Worker lado Z (PRL: $p_T^\mu>27, 66<m<116$, $p_T^Z<2,15$, $R=0.4$, tracks $p_T\ge 0.5, |\eta|<2.4$, opcional `AREA_SUB`). | Chamado por `run_sigma_eff.sh`; importa `jets_area`, `pyhepmc`, `fastjet`. | `partial_sigeff_<label>_<tag>.npz`. | `principal` | `analysis/sigma_eff_prl/src/` |
| `analysis/MC/src/sigma_eff_prl/merge_sigma_eff.py` | Mescla `partial_sigeff_*.npz`, valida `grid` e `meta_*`, empilha arrays por job. | Lê saída de `ana_sigma_eff_worker.py`. | `merged_sigeff.npz`. | `principal` | `analysis/sigma_eff_prl/src/` |
| `analysis/MC/src/sigma_eff_prl/sigma_jet_worker.py` | Worker lado jato PRL ($R=0.4, |y|<2$, tracks $p_T\ge 0.5, |\eta|<2.4$, `--area-sub`, `S1, S2`). | Chamado por `run_sigma_jet.sh` e importado por `sigma_eff_prl/extract_sigma_eff.py`; importa `jets_area`. | `partial_sjet_<stem>.npz`. | `principal` | `analysis/sigma_eff_prl/src/` |
| `analysis/MC/src/sigma_eff_prl/sigma_eff_boot.py` | Bootstrap por job/arquivo, covariância entre limiares, `gls_const` e `bootstrap_r152`. | Importado por `sigma_eff_prl/extract_sigma_eff.py` e `extract_r152.py`. | Matrizes de covariância e médias GLS. | `principal` | `analysis/common/statistics/bootstrap.py` |
| `analysis/MC/src/sigma_eff_prl/extract_sigma_eff.py` | Extrai $\sigma_{\rm eff}(p_{tj,\min})$ pela Eq. (5) do PRL + plateau GLS bootstrap + checagem de `meta_*`. | Lê `merged_sigeff.npz`, HardQCD `.xsec.json`, `partial_sjet_*.npz`; importa `sigma_jet_worker`, `sigma_eff_boot`. | `sigma_eff_extraction_<cz>.png`, `sigma_eff_summary_<cz>.txt`, `sigma_eff_cov_<cz>.txt` (ex.: `results/figures/plots_sigma_eff/`). | `principal` | `analysis/sigma_eff_prl/src/` |
| `analysis/MC/src/sigma_eff_prl/extract_r152.py` | Calcula $r_{15/2}$ (Eq. 6 do PRL) com bootstrap correlacionado (`|y|<2` e `_ally`) e plota estilo Fig. 4. | Lê `merged_sigeff.npz`; importa `sigma_eff_boot`. | `r152.png`, `fig4_paper_style.png`, `r152_summary.txt` (`results/figures/plots_sigma_eff/`). | `principal` | `analysis/sigma_eff_prl/src/` |
| `analysis/MC/src/sigma_eff_prl/check_onoff.py` | Testes de sanidade ON vs OFF (pureza MPI, razão $p_T^Z$, split-half null test). | Lê `merged_sigeff.npz`. | Diagnósticos em stdout / plots. | `validacao` | `analysis/sigma_eff_prl/src/` |
| `analysis/MC/src/sigma_eff_prl/run_sigma_eff.sh`, `submit_sigma_eff.sub`, `run_sigma_jet.sh`, `submit_sigma_jet.sub`, `files_sjet.txt` | Wrappers, submits Condor e lista de 700 arquivos HardQCD (`mpion`). | Executam `ana_sigma_eff_worker.py` e `sigma_jet_worker.py` (`files_sjet.txt` duplicado em `analysis/mix/job/`). | Partials no AFS. | `principal` | `analysis/sigma_eff_prl/{scripts,condor}/` |

### 1.3 `analysis/MC/src/prd/`, `prl/`, `common/`, `eventmixing/`, `bin/`, `jobs/`
| Arquivo | Função | Dependências | Resultados produzidos | Status | Destino proposto |
|---|---|---|---|---|---|
| `analysis/MC/src/prd/ana_zjets_MPIobs_prd.py` | Script sequencial standalone para observáveis PRD (100 ON + 100 OFF hardcoded). | `pyhepmc`, `fastjet`, `matplotlib`. | `Zjets_MPIobs_ONxOFF_PRD.png`. | `legado` | `legacy/analysis_prd/` |
| `analysis/MC/src/prd/ana_zjets_MPIobs_prd_worker.py` | Worker Condor PRD (multiplicidade, $\Delta p_T^{\rm rel}$, $\Delta S$ em `inclusive` e `enhanced` $p_T^Z<10$). | Chamado por `bin/run_ana_mc_prd.sh`. | `partial_prd_<label>_<idx>.npz`. | `principal` | `analysis/prd_observables/src/` |
| `analysis/MC/src/prd/ana_zjets_MPIobs_prd_merge.py` | Mescla `partial_prd_{on,off}_*.npz` e gera plots ON vs OFF. | Chamado por `bin/run_merge_prd.sh`. | PNGs PRD ON vs OFF. | `principal` | `analysis/prd_observables/src/` |
| `analysis/MC/src/prd/stats_prd.py` | Soma `partial_prd_{on,off}_*.npz` e gera tabela estatística por bin. | Chamado por `bin/run_merge_prd.sh stats`. | `results/tables/statistics_summary.txt`, `98.txt`. | `principal` | `analysis/prd_observables/src/` |
| `analysis/MC/src/prl/ana_zjets_MPIobs_prl.py` | Script sequencial standalone PRL Figs. 2, 3 e 5 (10+10 arquivos `/prd/` hardcoded; bug $\rho$ full em tracks). | `pyhepmc`, `fastjet`. | `Zjets_lowPtZ2GeV_highPurityMPI_ONxOFF_PRL.png`. | `legado` (ou `em revisão` para referência) | `legacy/analysis_prl/` |
| `analysis/MC/src/prl/ana_zjets_PRL_worker.py` | Worker Condor PRL Figs. 2–5 + classificação partônica BFS de HS (`1HS`, `2HS`, `3HS`). | Chamado por `bin/run_ana_mc_prl.sh`. | `partial_prl_<label>_<idx>.npz`. | `principal` (em revisão: divergências Fig. 3/4/5) | `analysis/prl_observables/src/` |
| `analysis/MC/src/prl/ana_zjets_PRL_merge.py` | Mescla `partial_prl_{on,off}_*.npz` e gera plots Figs. 2–7. | Chamado por `bin/run_merge_prl.sh`. | `PYPH_Zj_Fig{2..7}_*.png`. | `principal` (em revisão: bugs de erro) | `analysis/prl_observables/src/` |
| `analysis/MC/src/common/ctrl_plots_worker.py` & `ctrl_plots_merge.py` | Plots de controle (Z, múons, jatos, multiplicidade) com cortes PRD. | Chamados por `bin/run_ana_mc_prd.sh cplots` e `run_merge_prd.sh cplots`. | `ctrl_<sample>_<idx>.npz` e PNGs. | `validacao` | `analysis/prd_observables/src/` |
| `analysis/MC/src/common/ana_zjets_MPIobs_prd_merge_compare.py` | Comparação de 4 curvas (POWHEG+Pythia8 vs Pythia8-only, ON/OFF) para PRD. | Lê `partial_prd_*.npz` (paths hardcoded). | PNGs de comparação PRD. | `principal` | `analysis/prd_observables/src/` |
| `analysis/MC/src/common/ana_zjets_PRL_merge_compare.py` | Comparação de 4 curvas (POWHEG+Pythia8 vs Pythia8-only, ON/OFF) para PRL. | Lê `partial_prl_*.npz` (paths hardcoded). | PNGs de comparação PRL. | `principal` | `analysis/prl_observables/src/` |
| `analysis/MC/src/eventmixing/ana_zjets_MPIobs_prd_merge_mix.py` | Sobrepõe ON, OFF e MIX para observáveis PRD. | Chamado por `bin/run_merge_prd.sh mix` (quebrado: espera `mix_template_fit.txt`). | `ZJ_ZToMuMu_MIX_*.png`. | `validacao` / `principal` | `analysis/prd_observables/src/` |
| `analysis/MC/src/eventmixing/ana_zjets_PRL_merge_mix.py` | Sobrepõe ON, OFF e MIX para PRL Figs. 2, 3 (closure), 4, 6. | Chamado por `bin/run_merge_prl.sh mix`. | `PYPH_Zj_MIX_*.png`. | `validacao` / `principal` | `analysis/prl_observables/src/` |
| `analysis/MC/src/eventmixing/make_file_list_mixing.py` & `file_list_mixing.txt` | Emparelha 600 arquivos Z-only com 600 Dijet-only. | Usado no preparo de listas para mixing. | `file_list_mixing.txt`. | `legado` (ver `analysis/mix/job/make_file_list_mixing.py`) | `legacy/` |
| `analysis/MC/bin/*.sh` (6 scripts) & `analysis/MC/jobs/*` (10 arquivos) | Wrappers e `.sub` para PRD, PRL, control plots e mixing (`prepare_hepmc_list.sh` duplicado em `cmssw_simulation`). | Executam os workers/merges de `analysis/MC/src/`. | Jobs Condor. | `principal` (corrigir quebrados) | `batch/` e diretórios de cada pipeline |

---

## 2. `analysis/mix/`

### 2.1 `analysis/mix/src/`
| Arquivo | Função | Dependências | Resultados produzidos | Status | Destino proposto |
|---|---|---|---|---|---|
| `analysis/mix/src/mix_events_worker.py` | **Mixer oficial v2**: combina Z-only (MPI off) com $N\in\{1,2\}$ HardQCD (MPI off) em bins de `pTHat` com pesos $\sigma_{\rm sel}^N/(N!K)$, inserindo vértices `21`/`31`. | Chamado por `analysis/mix/bin/run_mixing.sh`; lê `.xsec.json`. | `<out>.hepmc.gz` + `.mix.json`. | `principal` | `analysis/event_mixing/src/` |
| `analysis/mix/src/val_common.py` | Biblioteca compartilhada dos workers de validação (`split_mix_event`, `event_key`, `cluster`, `find_z_loose`, `select_z_analysis`, `Acc`). | Importado por `val_*_worker.py`, `test_overlap.py`, `test_validation.py`. | N/A (módulo). | `validacao` | `analysis/event_mixing/src/` |
| `analysis/mix/src/val_zside_worker.py`, `val_dijet_worker.py`, `val_combined_worker.py`, `val_mixcheck_worker.py`, `val_merge.py` | Suíte completa de validação do event mixing (cinemática Z/dijet, $\sigma_{\rm jet}/\sigma_{\rm sel}$, `VIF_Z`/`VIF_P`, independência separada vs conjunta). | Chamados por `analysis/mix/bin/run_validation.sh`; importam `val_common`. | `VAL_*.png`, `VAL_summary.txt`, `VAL_summary.json` (`71 PASS, 8 WARN`). | `validacao` | `analysis/event_mixing/src/` |
| `analysis/mix/src/test_overlap.py` & `test_validation.py` | Testes sintéticos end-to-end da suíte `val_*` e do mixer (`test_validation.py` com path quebrado na linha 8). | Importam `val_common` e invocam workers via subprocesso. | Diagnóstico PASS/FAIL sintético. | `validacao` | `tests/integration/` |
| `analysis/mix/src/fit_mpi_dps.py` | Ajuste independente `v8` ($R_{\rm MPI} = A_{\rm fit} T_{\rm DPS}$) em 16 observáveis com Jacobiano completo de normalização e `--vif-z`/`--vif-p`. | Lê `merged_onoffmix.npz`. | `fit_MPI_DPS_*.png`, `fit_mpi_dps_summary.txt` (`analysis/mix/plots/fit_mpi_dps/`). | `validacao` / `experimental` (abordagem independente) | `analysis/experimental/exploratory_studies/` (ou `event_mixing/`) |
| `analysis/mix/src/ana_onoffmix_worker.py` | Worker v1 `on`/`off`/`mix` (PRD + `njets_above` acumulado em um único `.npz` somado no merge). | Chamado por `analysis/mix/bin/run_onoffmix.sh`. | `partial_onoffmix_<label>_<tag>.npz`. | `legado` (alimenta `ana_onoffmix_merge.py` -> `fit_mpi_dps.py`; confirmar antes de mover) | `legacy/onoffmix_v1/` |
| `analysis/mix/src/ana_onoffmix_merge.py` | Merge v1 que gera `merged_onoffmix.npz` (contém bug $1/\Delta$ em `pure_sumw` e plot misto). | Lê `partial_onoffmix_*.npz`; alimenta `fit_mpi_dps.py` e `mix/extract_sigma_eff.py`. | `merged_onoffmix.npz`, `ONOFFMIX_*.png`. | `legado` (corrigir se `fit_mpi_dps.py` continuar usando `merged_onoffmix.npz`) | `legacy/onoffmix_v1/` |
| `analysis/mix/src/patch_worker_njets_above.py` | Script pontual de patch já aplicado em `ana_onoffmix_worker.py`. | Ninguém. | Nenhum. | `legado` | `legacy/patches/` |
| `analysis/mix/src/compare_mpi_dps.py` | Comparação antiga de formas `T_MPI` vs `T_DPS` (subtrai duas densidades unitárias `on-off`). | Chamado por `run_compare_mpi_dps.sh` (quebrado). | Plots antigos. | `legado` | `legacy/onoffmix_v1/` |
| `analysis/mix/src/extract_xsec_worker.py` & `merge_and_fit.py` | Pipeline antigo de $\sigma_{\rm eff}$ assumindo `dijetonly` MinBias (média simples de `sigma_gen_pb`). | Chamado por `run_xsec.sh` (`submit_xsec.sub`). | `partial_xsec_*.json`, `FIT_*.png`. | `legado` | `legacy/onoffmix_v1/` |
| `analysis/mix/src/sigma_jet_worker.py` | Worker v2 de $\sigma_{\rm jet}$ ($R=0.5$, sem tracks default, retorna 5-tupla `S1, S2, E2, E2_excl, nev`). | Chamado por `analysis/mix/bin/run_sigma_jet.sh`; usado por `fit_prd/extract_sigma_eff.py` (`partial_sjet`). | `partial_sjet_<stem>.npz`. | `principal` (em uso por `fit_prd`) / revisar unificação | `analysis/dps_template_fit/src/` |
| `analysis/mix/src/sigma_eff_boot.py` & `extract_sigma_eff.py` | Bootstrap + extrator Eq. (5) v2 ($R=0.5$, `cz2`/`cz10`, crash sem `--partials`). | Lê `merged_onoffmix.npz` e `partial_sjet`. | `sigma_eff_extraction_{cz2,cz10}.png`, `sigma_eff_{summary,cov}_{cz2,cz10}.txt`. | `legado` (substituído por `sigma_eff_prl/` v3; manter até rastrear campanha) | `legacy/sigma_eff_v2/` |
| `analysis/mix/src/toy_boot.py` | Calibração com brinquedos (Pareto) para testar cobertura do bootstrap GLS. | Importa `sigma_eff_boot.py`. | Saída em stdout. | `validacao` | `tests/unit/` |

### 2.2 `analysis/mix/bin/`, `job/`, `plots/` e `analysis/test/`
| Arquivo | Função | Dependências | Resultados produzidos | Status | Destino proposto |
|---|---|---|---|---|---|
| `analysis/mix/bin/*.sh` (7 scripts) & `analysis/mix/job/*` (16 arquivos) | Wrappers, `.sub` e geradores de listas para mixing, onoffmix v1, sjet, validação, xsec, fit/compare (`run_compare_mpi_dps.sh` quebrado). | Executam scripts de `analysis/mix/src/`. | Partials e listas. | Misto (`principal`/`validacao`/`legado`) | Separar por pipeline em `batch/` / pipeline correspondente |
| `analysis/mix/plots/*` | Resultados salvos (`fit_mpi_dps_summary.txt`, `sigma_eff_summary_{cz2,cz10}.txt`, `VAL_summary.{txt,json}`). | Gerados pelos scripts de `analysis/mix/src/`. | Ver `docs/audit_comparisons.md`. | Resultados produzidos | `results/campaigns/` ou `results/legacy/` após rastreamento |
| `analysis/test/ana_zjets_features_worker.py` | Worker experimental que gera `partial_prd_*.npz` + `ntuple_features_*.npz` (DNN). | Chamado por `analysis/test/run_ana_mc_prd.sh`. | `partial_prd_*.npz` (ntuple é descartada pelo `.sh`). | `experimental` | `analysis/experimental/machine_learning/features/` |
| `analysis/test/hardqcd/calc_sigma_second_scatter.py` | Calcula $\sigma_{\text{2nd,fid}}$ em 12 bins HardQCD ($R=0.5, \ge 2$ jatos); bug: não filtra `mpi=on/off`. | Lê `.hepmc.gz` + `.xsec.json` no EOS. | `sigma_second_scatter.{json,txt}`. | `experimental` | `analysis/experimental/exploratory_studies/` |
| `analysis/test/{run_ana_mc_prd.sh,submit_worker_prd.sub,file_list_all.txt}` | Wrapper/submissão de teste (1.26 MB `file_list_all.txt`). | Invoca `ana_zjets_features_worker.py`. | Logs/testes. | `experimental` / quebrado | `analysis/experimental/` (lista fora do Git ou compacta) |

---

## 3. `mc_generation/`, `cmssw_simulation/`, `tests/`, `notebooks/` e `results/`

### 3.1 `mc_generation/`
| Arquivo | Função | Dependências | Resultados produzidos | Status | Destino proposto |
|---|---|---|---|---|---|
| `mc_generation/powheg/bin/{Zj_mll60_120_13TeV_prd.input,Zj_MiNNLO_mumu_13TeV_prd.input,run_gridpack_master.sh,run_gridpack_MINNLO.sh,run_lhe_gridpack_NLO.sh,run_lhe_gridpack_MINNLO.sh}` & `powheg/jobs/*.sub` & `generate_minnlo_lhe_to_eos.sh` | Geração de gridpacks e LHEs POWHEG NLO e MiNNLO para `Z->mumu`. | Usam `genproductions` / CVMFS / HTCondor. | Gridpacks e `.lhe` no EOS. | `principal` | `mc_generation/powheg/` |
| `mc_generation/powheg/bin/powheg.input` | Card NLO antigo sem `mllmin/mllmax`, não referenciado por `run_gridpack_master.sh`. | Ninguém. | Nenhum. | `legado` | `legacy/mc_generation/` |
| `mc_generation/pythia8/src/gen_Zj_prd_sps_zip.cc` | Gerador LO Pythia8 (A14, `.hepmc.gz`) com cópia de pártons `|st|=33,34` como `status=77` (truth DPS/SPS). | Compilado por `condor/run_gen_prd_zip.sh` (mascopiado como `gen_Zj_prd_zip.cc`!). | `.hepmc.gz` no EOS `.../truth/on`. | `principal` | `mc_generation/pythia8/src/` |
| `mc_generation/pythia8/src/gen_zjets_prl.cc` & `condor/{prl_run_wrapper.sh,prl_submit_jobs.sub}` | Gerador LO Pythia8 (Monash 2013, `.hepmc` não comprimido). | Independente. | `.hepmc` no EOS `.../prl/`. | `principal` | `mc_generation/pythia8/` |
| `mc_generation/pythia8/src/gen_z.cc`, `gen_j_hardqcd.cc` & `condor/run_gen_z.sh`, `bin/run_gen_j_hardqcd.sh`, `*.sub` | Geradores status-1 (`.hepmc.gz` + `.xsec.json` no HardQCD) para *event mixing* e $\sigma_{\rm jet}$. | Alimentam `mix_events_worker.py` e `sigma_jet_worker.py`. | `.../mixing/Zonly/off` e `.../mixing/DijetOnly`. | `principal` | `mc_generation/pythia8/` |
| `mc_generation/pythia8/src/gen_zj_secondhard.cc` & `bin/run_gen_zj_secondhard.sh`, `condor/submit_gen_zj_secondhard.sub` | Gerador nativo DPS (`SecondHard:TwoJets`, `MPI=on`, status-1 + status-77, `.hepmc.gz` + `.xsec.json`). | Usado em `verify_truth.py`. | `.../truth/secondhard/`. | `validacao` | `mc_generation/pythia8/` |
| `mc_generation/pythia8/src/shower_zjets_prd_sts1_zip.cc` & `condor/{run_shower_prd_zip.sh,submit_shower_prd.sub,prepare_lhe_list.sh,file_list_lhe_all.txt}` | Shower ativo POWHEG LHE -> Pythia8 (A14, status-1, `.hepmc.gz`). **Falta `PowhegHooks.h`.** | Lê LHEs do EOS. | `.hepmc.gz` POWHEG+Pythia8. | `principal` (**em revisão crítica**) | `mc_generation/pythia8/` |
| `mc_generation/pythia8/src/{gen_zjets_prd.cc,gen_Zj_prd_zip.cc,powheg_shower_zjets_prd.cc}` & `condor/{run_wrapper.sh,submit_jobs.sub,run_shower_prd.sh}` | Versões antigas sem compressão ou sem status-77/status-1. | Substituídas por `gen_Zj_prd_sps_zip.cc` e `shower_zjets_prd_sts1_zip.cc`. | Amostras antigas no EOS. | `legado` | `legacy/mc_generation/` |
| `mc_generation/pythia8/src/{gen_zj_sps.cc,sps_to_npz.py}` & `bin/run_gen_sps.sh`, `condor/submit_gen_sps.sub` | Fluxo alternativo direto para `.cat.txt`/`.npz` sem HepMC (renomeado e atualmente quebrado). | `sps_to_npz.py` importa `onoff_common`. | `.npz` truth. | `experimental` (quebrado) | `mc_generation/pythia8/` (ou `legacy/` se não for usado) |
| `mc_generation/pythia8/src/gen_j_mini_bias.cc` & `condor/{run_gen_j_mini_bias.sh,submit_gen_j_mini_bias.sub}` | Gerador MinBias (`SoftQCD:nonDiffractive`); substituído por `HardQCD` em bins + cadeia quebrada. | Ninguém (quebrado). | Nenhum ativo. | `legado` | `legacy/mc_generation/` |
| `mc_generation/test/{check_lhe_zjets.py,verify_truth.py,onoff_common.py,run_verify_truth.sh,verify_truth.sub,submit_verify_sh.sub,*.txt}` | Validação LHE (PRL) e validação de truth-tagging (`status=77` e `33`) + fechamento `SecondHard`. | `onoff_common.py` duplicado de `fit_prd/`. | Diagnósticos e `.npz` de truth. | `validacao` | `mc_generation/validation/` (usando `common`) |

### 3.2 `cmssw_simulation/`, `tests/`, `notebooks/`, `results/`
| Arquivo | Função | Dependências | Resultados produzidos | Status | Destino proposto |
|---|---|---|---|---|---|
| `cmssw_simulation/Run2_2017_UL/MPI_Zjets_MC_UL2017/configs/step{0..4}_*.py`, `jobs/*`, `metadata/*` | Cadeia completa `CMSSW_10_6_48_patch1` GEN->MINIAODSIM (2017H Low-PU). `step2` tem 3.67 MB (lista DBS). | Lê `.hepmc.gz` via FIFO em `run_sim.sh` (`prepare_hepmc_list.sh` duplicado). | `miniaod_<on\|off>_<id>.root` no EOS. | `principal` (corrigir `initialSeed` fixo) | `cmssw_simulation/Run2_2017_UL/` |
| `tests/validate_finalstate.py`, `tests/npz/check_npz_diagnostics.py` | Validação full vs status-1 (KS test) e auditoria de normalização/overflow em `.npz` PRD. | `pyhepmc`, `fastjet`, `numpy`. | PDFs e diagnósticos. | `validacao` | `tests/physics/` |
| `tests/{investigate_weights.py,log_ana.py}` | Inspeção de pesos HepMC e parser de logs Condor. | `pyhepmc` / logs AFS. | Saída em stdout. | `experimental` / utilitário | `tests/unit/` ou `batch/scripts/` |
| `tests/shower_zjets_prd_sts1.cc` | Protótipo intermediário não comprimido do shower POWHEG. | Substituído por `shower_zjets_prd_sts1_zip.cc`. | Nenhum. | `legado` | `legacy/mc_generation/` |
| `tests/pureDPS/{gen_zjets_dps.cc,run_wrapper.sh,submit_jobs.sub}` | Protótipo inicial 1k-eventos de `SecondHard` (CR off, quebrado no `.sub`). | Substituído por `gen_zj_secondhard.cc`. | Nenhum ativo. | `legado` | `legacy/mc_generation/` |
| `tests/rivet/{MyZJetsAnalysis.cc,MyZJetsAnalysis.plot,run_rivet.sh,submit_rivet.sub,use_rivet.txt,teste_*.yoda}` | Plugin Rivet PRD + 2 arquivos `.yoda` de 15 MB cada (bug de double-weight no `.cc`, `queue N` no `.sub`). | Rivet 3+. | `teste_on.yoda`, `teste_off.yoda`. | `experimental` | `tests/physics/rivet/` (avaliar `.yoda`) |
| `notebooks/{parquet_gen.py,Untitled.ipynb,Untitled1.ipynb}` | Extração de features DNN (`.parquet`) e protótipo PyTorch (`Untitled1.ipynb` 1.67 MB com plots embutidos). | `pyhepmc`, `fastjet`, `torch`, `pyarrow`. | `zjets_mpi_dataset.parquet` no EOS. | `experimental` | `analysis/experimental/machine_learning/` |
| `results/figures/plots_sigma_eff/*`, `results/figures/sigma_eff_prd/*`, `results/tables/*` | Resultados finais/preliminares (`r152_summary.txt`, `sigma_eff_summary_{cz2,cz15}.txt`, `fit_v3_results_all_{ge2,eq2}.json`, `statistics_summary.txt`, `98.txt`). | Gerados por `sigma_eff_prl`, `fit_fdps.py`, `stats_prd.py`. | Números da análise. | Em revisão | `results/campaigns/` (após auditoria de proveniência) |

---

## 4. Scripts Quebrados — Classificação da Natureza do Problema

| Script | Natureza do Problema | Descrição Exata |
|---|---|---|
| `analysis/mix/bin/run_compare_mpi_dps.sh` | **Sintaxe** | Contém blocos literais ```` ``` ```` de Markdown dentro do bash `if` (linhas 29, 35, 41, 47). |
| `analysis/MC/bin/run_mixing.sh` & `jobs/submit_mixing.sub` | **Arquivo inexistente / Condor** | Chama `src/eventmixing/mix_events_worker.py` (inexistente ali; está em `analysis/mix/src/`); `.sub` transfere `make_file_list_mixing.py` em vez do worker; triple slash `///eos/`. |
| `analysis/MC/bin/run_merge_prd.sh` | **Arquivo inexistente / Lógica** | Exige `mix_template_fit.txt` (linha 120), nunca gerado por `ana_zjets_MPIobs_prd_merge_mix.py`. |
| `analysis/mix/src/extract_sigma_eff.py` | **Dependência / Tupla incompatível + Argumento** | Sem `--partials`, espera 3-tupla de `count_file()` mas `mix/src/sigma_jet_worker.py` retorna 5-tupla e lê `a.jet_eta` inexistente; `--pt-min-grid` tem default de 15 pts incompatível com 12 pts do `.npz`. |
| `analysis/mix/src/test_validation.py` | **Caminho incorreto** | Linha 8 aponta para `analysis/mix/mix_events_worker.py` em vez de `analysis/mix/src/mix_events_worker.py`. |
| `analysis/mix/bin/run_mixing.sh` | **Configuração Condor / Caminho** | Linha 48 usa path fixo no AFS em vez do arquivo transferido localmente. |
| `analysis/mix/job/submit_xsec.sub` | **Configuração Condor** | Logs `output`/`error` sem `$(Process)` sobrescrevem uns aos outros. |
| `analysis/mix/job/submit_{fit,compare}_mpi_dps.sub` | **Configuração Condor** | Não carregam LCG setup nem transferem scripts/inputs. |
| `analysis/test/run_ana_mc_prd.sh` & `submit_worker_prd.sub` | **Lógica / Configuração Condor** | `.sh` descarta `ntuple_features_*.npz`; `.sub` tem `$(MODE)` indefinido e `logs/logs/`. |
| `mc_generation/pythia8/condor/submit_gen_j_mini_bias.sub` & `run_gen_j_mini_bias.sh` | **Arquivo inexistente** | Referenciam `run_gen_dijet.sh` e `src/gen_dijet.cc` (nomes antigos de `gen_j_mini_bias.cc`). |
| `mc_generation/pythia8/condor/submit_gen_sps.sub` & `bin/run_gen_sps.sh` | **Arquivo inexistente / Caminho** | Referenciam `run_gen_truth.sh`, `src/gen_zj_truth.cc` e `analysis/mix/src/truth_to_npz.py` (arquivos renomeados para `gen_zj_sps.cc` e `sps_to_npz.py`). |
| `mc_generation/pythia8/condor/submit_gen_{prd_zip,zj_secondhard}.sub` | **Configuração Condor** | Passam `$(SEED)` não definido no bloco ativo (quebra se descomentar bloco `off` com `SEED=501`). |
| `tests/pureDPS/submit_jobs.sub` & `run_wrapper.sh` | **Arquivo incompatível** | `.sub` transfere `gen_zjets_dps.cc`, `.sh` compila `gen_zjets_prd.cc`. |
| `tests/rivet/{submit_rivet.sub,run_rivet.sh,MyZJetsAnalysis.cc,MyZJetsAnalysis.plot}` | **Condor / Lógica física** | `queue N` literal; `sed` 1-indexed falha no job 0; `MyZJetsAnalysis.cc` aplica double-weight no Rivet 3+. |
| `mc_generation/pythia8/src/*shower*.cc` (3 arquivos) | **Lógica física** | Definem `POWHEG:*` sem `#include "Pythia8Plugins/PowhegHooks.h"` nem `setUserHooksPtr(...)`. |
| `analysis/MC/src/fit_prd/extract_sigma_eff.py` | **Lógica física / estatística** | Mismatch `eq2` (`R`, `sigma_B`) vs `ge2` (`fit_v3_results_all_ge2.json`); `dR` sem pesos; omite $\delta f_{\rm DPS}$ e $\delta \sigma_B$. |

---

## 5. Duplicações Exatas e Artefatos Especiais

### 5.1 Os 4 Grupos Exatamente Idênticos
1. `prepare_hepmc_list.sh`: `analysis/MC/jobs/prepare_hepmc_list.sh` == `cmssw_simulation/Run2_2017_UL/MPI_Zjets_MC_UL2017/jobs/prepare_hepmc_list.sh`
2. `onoff_common.py`: `analysis/MC/src/fit_prd/onoff_common.py` == `mc_generation/test/onoff_common.py`
3. `files_sjet.txt`: `analysis/MC/src/sigma_eff_prl/files_sjet.txt` == `analysis/mix/job/files_sjet.txt`
4. `fit_v3_results_all_ge2.json`: `results/figures/sigma_eff_prd/fit_v3_results_all_ge2.json` == `results/figures/plots_sigma_eff/fit_v3_results_all_ge2.json`

### 5.2 Artefatos Grandes / Especiais
- `cmssw_simulation/.../configs/step2_DIGI_RAW_cfg.py` (~3,67 MB): **Preservar** (lista de pileup gerada pelo `cmsDriver.py`).
- `notebooks/Untitled1.ipynb` (~1,67 MB): limpar outputs embutidos e renomear na Etapa 2.
- `analysis/test/file_list_all.txt` (~1,26 MB, 9.999 linhas): avaliar se permanece como lista de referência ou é gerado sob demanda.
- `tests/rivet/teste_on.yoda` e `teste_off.yoda` (~15 MB cada): avaliar individualmente na Etapa 2/4 se permanecem como fixtures de regressão ou saem do Git.
