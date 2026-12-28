# Mapa do Repositório — `MPI_Zjet`

> **Raiz real do repositório Git:** `H:/Nova pasta/projetos_antiG/ZJets_mpi/MPI_Zjet`  
> **Remote `origin`:** `https://github.com/Geraldes-Matheus/MPI_Zjet.git` | **Branch:** `main`  
> **Nota:** A pasta pai (`ZJets_mpi/`) contém apenas `MPI_Zjet/`; todo trabalho Git e descoberta de `.agents/` deve usar `MPI_Zjet/` diretamente como workspace.

---

## 1. Estrutura de Diretórios de Topo

| Caminho | Papel |
|---|---|
| `README.md`, `PROJECT_STATUS.md`, `DECISIONS.md`, `CONTEXT.txt`, `UPDATES.txt` | Governança, decisões (`DECISION-001`..`007`), estado de pipelines e histórico (`[update001]`..`[update034]`). |
| `.agents/` | Regras (`rules/planning-only.md`) e definição dos 6 agentes (`agents/*.md`). |
| `docs/` | Documentação hierárquica (`physics_definitions.md`, `statistical_methods.md`, `workflows.md`, `datasets_eos.md`, `reproducibility.md`, `literature_dps_audit.md`, `inventory.md`, `audit_comparisons.md`, `physics_audit_etapa3.md`) + `agent_context/`. |
| `config/` | Templates portáveis (`cern.env.example`, `paths.example.env`, `condor_paths.inc.example` com `OUTPUT_BASE` no EOS pessoal) e `paths.py`. |
| `batch/` | Empacotamento Condor (`scripts/{build_job_package,worker_bootstrap,prepare_hepmc_list}.sh`, `worker_bootstrap.sh` com `save_output_file()` via `xrdcp`), `lists/` e `templates/`. |
| `mc_generation/` | Geração MC (`powheg/`, `pythia8/`, `validation/`). |
| `cmssw_simulation/` | Cadeia `CMSSW_10_6_48_patch1` UL2017 Low-PU (`Run2_2017_UL/MPI_Zjets_MC_UL2017/`). |
| `analysis/` | Biblioteca pura (`common/`) e pipelines ativos (`sigma_eff_prl/`, `event_mixing/`, `dps_template_fit/`, `prd_observables/`, `prl_observables/`, `data_das/`, `experimental/`). |
| `data/` | `README.md` com catálogo de amostras MC e pendências CMS/DAS. |
| `notebooks/` | Protótipos ML/DNN (`parquet_gen.py`, `Untitled.ipynb`, `Untitled1.ipynb`). |
| `results/` | Campanhas `results/campaigns/campaign_001..009/` (com `metadata.json`) e `legacy/README.md` (plots/pesos grandes ficam em `/eos/user/m/mgeralde/mestrado/MPI/`). |
| `tests/` | Suíte em 9 níveis (`unit/` 39 testes, `integration/`, `physics/`, `condor/`, `regression/`, `rivet/`, `TEST_REPORT.md`). |
| `legacy/` | Código, scripts, testes e figuras/tabelas antigos arquivados (`update033`, `DECISION-001`). |

---

## 2. Principais Módulos e Scripts Ativos

### 2.1 `mc_generation/` e `cmssw_simulation/`
- **MiNNLO + Pythia8 CMS CP5 (ativos):** `mc_generation/pythia8/src/{shower_minnlo_cp5_hepmc.cc,shower_minnlo_cp5_truth.cc,shower_minnlo_cp5_truth_v2.cc,gen_j_hardqcd_cp5.cc,sps_to_npz.py}`, `mc_generation/powheg/condor/{submit_minnlo_cp5.sub,submit_minnlo_cp5_truth.sub,submit_minnlo_cp5_truth_v2.sub}`.
- **POWHEG LHE & NLO (cards/gridpacks):** `mc_generation/powheg/bin/{Zj_MiNNLO_mumu_13TeV_prd.input,Zj_mll60_120_13TeV_prd.input,run_gridpack_*.sh,run_lhe_gridpack_*.sh}`, `mc_generation/powheg/generate_minnlo_lhe_to_eos.sh`.
- **Pythia8 LO / Mixing / Validação:** `mc_generation/pythia8/src/{gen_Zj_prd_sps_zip.cc,gen_zjets_prl.cc,gen_z.cc,gen_j_hardqcd.cc,gen_zj_secondhard.cc,shower_zjets_prd_sts1_zip.cc}`.
- **Validação MC (migrado):** `mc_generation/validation/{check_lhe_zjets.py,verify_truth.py}`.
- **CMSSW UL2017:** `cmssw_simulation/Run2_2017_UL/MPI_Zjets_MC_UL2017/configs/{step0_GEN_cfg.py,step0_GEN_seeded_cfg.py,step1_SIM_cfg.py,step2_DIGI_RAW_cfg.py,step3_RECO_cfg.py,step4_MINIAODSIM_cfg.py}` e `jobs/{run_sim.sh,submit_mpi.sub}`.

### 2.2 `analysis/` (Biblioteca Comum + Pipelines Migrados)
- **`analysis/common/` (biblioteca pura, `DECISION-002`):**
  - `physics/{selections.py,jets.py,observables.py}`
  - `statistics/{bootstrap.py,uncertainties.py,histogram_merge.py}`
  - `io/{hepmc.py,metadata.py,onoff_common.py}`
  - `plotting/style.py`
- **`analysis/sigma_eff_prl/src/`:** `ana_sigma_eff_worker.py`, `sigma_jet_worker.py`, `merge_sigma_eff.py`, `extract_sigma_eff.py`, `extract_r152.py`, `check_onoff.py`.
- **`analysis/event_mixing/src/`:** `mix_events_worker.py`, `val_common.py`, `val_{zside,dijet,combined,mixcheck}_worker.py`, `val_merge.py`.
- **`analysis/dps_template_fit/src/`:** `ana_onoffmix_worker_v2.py`, `ana_onoffmix_merge_v2.py`, `fit_fdps.py`, `closure_test.py`, `extract_sigma_2j.py`, `extract_sigma_eff.py`, `wave1_{diagnostics_plots,truth_scan_and_clf,models_and_injections}.py`, `plot_campaign009_results.py`.
- **`analysis/prd_observables/src/`:** `ana_zjets_MPIobs_prd_{worker,merge,merge_compare,merge_mix}.py`, `stats_prd.py`, `ctrl_plots_{worker,merge}.py`.
- **`analysis/prl_observables/src/`:** `ana_zjets_PRL_{worker,merge,merge_compare,merge_mix}.py`, `prl_stats_utils.py`.
- **`analysis/data_das/`:** `configs/*.json.tmpl`, `patches/patch_das_core_dps.py`, `scripts/{submit_das_crab,check_das_crab,apply_das_core_dps_patch,run_das_data_pipeline}.sh`, `src/das_to_onoff_npz.py`, `README.md`.
- **`analysis/experimental/`:** `exploratory_studies/{calc_sigma_second_scatter.py,fit_mpi_dps.py}` e `machine_learning/features/{ana_zjets_features_worker.py,parquet_gen.py,run_features.sh}`.

### 2.3 `tests/`
- `tests/TEST_REPORT.md` — matriz dos 9 níveis.
- `tests/unit/{test_common_modules,test_etapa3_physics,test_bloco1_improvements,test_bloco2_tools,test_wave1_validation_suite,test_plot_campaign009_results}.py`
- `tests/integration/{run_synthetic_e2e.py,test_validation.py,test_overlap.py}`
- `tests/physics/powheg_hooks_validation/{shower_powheg_validation.cc,run_hooks_comparison.sh,README.md}`

---

## 3. Fluxos Principais (Resumo)

1. **Geração MC $\to$ EOS:** `mc_generation/` gera `.hepmc.gz` + `.xsec.json` no EOS (`Z->mumu` ON/OFF, `Z-only` OFF, `HardQCD` em bins de $\hat{p}_T$ ON/OFF, `SecondHard` com `status=77`, `POWHEG+Pythia8` NLO e MiNNLO+CP5).
2. **Event Mixing:** `Z-only` (OFF) + `HardQCD` (OFF, bins de $\hat{p}_T$) $\to$ `mix_events_worker.py` $\to$ `MIX` (`.hepmc.gz` + `.mix.json`) $\to$ suíte `val_*.py` $\to$ `VAL_summary.{txt,json}`.
3. **Extração $\sigma_{\mathrm{eff}}$ (Eq. 5 PRL):** `sigma_eff_prl/` combina `ana_sigma_eff_worker` (Z ON/OFF) + `sigma_jet_worker` (HardQCD ON) $\to$ `merge_sigma_eff` $\to$ `extract_sigma_eff` (GLS bootstrap) + `extract_r152`.
4. **Template Fit & Pocket Formula (PRD):** `dps_template_fit/` processa ON/OFF/MIX em `ana_onoffmix_worker_v2` $\to$ `ana_onoffmix_merge_v2` (`merged_v2.npz`) $\to$ `fit_fdps` (`integral`, `rate_fit_joint`, `shape_fit`) + `extract_sigma_2j` $\to$ `extract_sigma_eff` (`eq2`/`ge2`).
5. **Diretórios Históricos:** `analysis/MC/`, `analysis/mix/`, `analysis/test/`, `mc_generation/test/`, `results/{figures,tables}/` e geradores obsoletos foram arquivados em `legacy/` (`update033`).
