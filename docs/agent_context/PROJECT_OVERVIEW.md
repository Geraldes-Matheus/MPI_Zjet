# Visão Geral do Projeto — `MPI_Zjet`

> **Modo operacional atual:** `PLANNING ONLY` por padrão (somente leitura), com saída mediante autorização explícita do usuário a cada etapa (ver `.agents/rules/planning-only.md`).

---

## 1. Identidade e Objetivo Científico

- **Projeto:** `MPI_Zjet` — Dissertação de Mestrado (Matheus Da Costa Geraldes, colaboração CMS / CERN; ver `CONTEXT.txt` e `README.md`).
- **Objetivo central:** Estudar **Multiple Parton Interactions (MPI)** e **Double Parton Scattering (DPS)** em eventos $Z(\to\mu^+\mu^-) + \text{jatos}$ em amostras Monte Carlo (**Pythia8** e **POWHEG+Pythia8**) onde a verdade é conhecida, extrair $f_{\mathrm{DPS}}$ e $\sigma_{\mathrm{eff}}$ por múltiplos métodos, testar a *pocket formula* (incluindo a razão $r_{15/2}$), validar a técnica de **Event Mixing** em MC e preparar a aplicação em dados reais do **CMS (Run 2017H Low-PU)** via **DasAnalysisSystem (DAS)** (`README.md`, `CONTEXT.txt`).

---

## 2. Referências Científicas Verificadas (`CONTEXT.txt`, `docs/physics_definitions.md`)

1. **PRD 93, 054019 (2016)** — R. Kumar, M. Bansal, S. Bansal, J. B. Singh: observáveis sensíveis a DPS ($\Delta p_T^{\mathrm{rel}}$, $\Delta S$, multiplicidade de jatos) e efeito do corte $p_T^Z < 10\text{ GeV}$ (amplia 3–4$\times$ a sensibilidade da multiplicidade, mas reduz sensibilidade de $\Delta p_T^{\mathrm{rel}}$ e $\Delta S$).
2. **PRL 132, 041901 (2024) + Supplementary Material** — J. R. Andersen, P. F. Monni, L. Rottoli, G. P. Salam, A. Soto-Ontoso: subtração ON−OFF e Eq. (5) para $\langle n(p_{T,\min}^j)\rangle_{\text{MPI-puro}}$ e $\sigma_{\mathrm{eff}}$, razão $r_{15/2}$ (Eq. 6 / Fig. 4), e $\Delta\phi_{12}$ em jatos carregados (Fig. 5 / Fig. 11).
3. **CMS Collaboration, JHEP 10 (2021) 176** (`arXiv:2105.14511`): estudo de $Z + \text{jatos}$ com variáveis sensíveis a DPS em colisões $pp$ a $13\text{ TeV}$.
4. **Relatório Summer Student (12 set 2025)** — M. Geralde (orient. P. L. S. Connor, A. Mehta, K. Cormier): *Event mixing* em CMS Run 2017H Low-PU via DAS (`applyPVshift`, `applyEventMixing`, `getDPSobservable`; demonstração qualitativa).

---

## 3. Ambiente de Software e Infraestrutura (`README.md`, `CONTEXT.txt`, `UPDATES.txt`)

- **Simulação e Física:** Pythia8 (`8.309`), HepMC2 (`2.06.10`), FastJet (`3.5.1.2`), POWHEG-BOX (NLO e MiNNLO), CMSSW (`CMSSW_10_6_48_patch1` para cadeia UL2017 em `cmssw_simulation/` e `CMSSW_13_3_3` para compilação MiNNLO+CP5 em `config/cern.env.example`), ROOT / DasAnalysisSystem (DAS).
- **Análise Python:** `LCG_106` (`x86_64-el9-gcc13-opt`, Python `3.11.9` no `lxplus`), `numpy`, `scipy`, `matplotlib`, `pyhepmc` (`2.16.1`), `fastjet`.
- **Produção e Armazenamento:** `lxplus` (CERN), HTCondor (empacotamento via `batch/scripts/build_job_package.sh` $\to$ `job_package.tar.gz`, `230 KB`), EOS CMS (`$EOS_BASE` para `.hepmc.gz`, `.lhe.gz`, `.root`, `truth_v2`), EOS pessoal (`$EOS_USER_BASE=/eos/user/m/mgeralde/mestrado/MPI` para `.npz` e plots via `save_output_file()` em `worker_bootstrap.sh`) e AFS (`$AFS_BASE` para código e logs Condor).

---

## 4. Separação de Gerações/Campanhas MC no Projeto

1. **Campanha Principal Ativa — CMS CP5 (`POWHEG MiNNLO Zj + Pythia8 CMS CP5`, Opção A):**
   - Tune oficial **CMS CP5** (`Tune:pp=14`, `Tune:ee=7`, `LHAPDF6:NNPDF31_nnlo_as_0118`) com `PowhegHooks` ativo (`nFinal=-1`, `MPIveto=0`), chuveirando cada evento LHE em duas saídas (`MPI ON` e `MPI OFF`) sobre o **mesmo LHE** por `GLOBAL_ID`.
   - **Nível de partícula concluído (`campaign_006..009`):** produzidos e validados **`40M ON + 40M OFF`** (`2000/2000` pares `p0..p1999`), **`74` jobs `MIX`** pré-filtrados (`5.39M` ev, veto `charged R=0.5 |eta|<2.0`), `HardQCD` CP5 (`MPI=on` 100 jobs / `8.5M` ev + `MPI=off`), e **`20M truth_v2`** (`1000/1000` jobs `p6000..p6999` com rastreamento `partonSystems`, 3 ramos `default`/`common_prl`/`ak4_full`, 22 colunas).
   - **Resultados consolidados (Campanha 009):** `rate_B` (`Cov` exata + IRLS anti-Peelle) fecha platô **`16.69 (-1.06/+1.21)` a `18.56 (-0.70/+0.76)` mb** (`cz2..cz20`, `p=0.28–0.77`) em acordo com a Verdade (`16.80–17.74 mb`) e concordância **`0.0%–1.2%`** entre `Event Mixing` e `MC Truth cDPS`. Código e resultados antigos já arquivados em `legacy/`. Próximo marco: **Bloco 3** (`[DATA-01]` DAS Run 2017H Low-PU + CMSSW FullSim).
2. **Campanhas Históricas Pré-CP5 e Códigos-Fonte Anteriores:**
   - Resultados históricos preservados em `results/campaigns/campaign_001..005/` (todos classificados como **campanhas históricas pré-CP5**; geradores/tunes individuais só são identificados quando sustentados pelos metadados ou códigos).
   - No código-fonte de `mc_generation/pythia8/src/`, permanecem configurados em **ATLAS A14** (`Tune:pp=21`: `gen_j_hardqcd.cc`, `gen_z.cc`, `gen_zj_secondhard.cc`, `gen_Zj_prd_sps_zip.cc`, `shower_zjets_prd_sts1_zip.cc`) e em **Monash 2013** (`Tune:pp=14` sem parâmetros CP5: `gen_zjets_prl.cc`). Não devem ser misturados fisicamente com a campanha ativa MiNNLO+CP5.

---

## 5. Arquitetura da Equipe de Agentes (`PLANNING ONLY` por Padrão)

A equipe em `.agents/agents/` segue a separação modular do repositório (`DECISION-001` a `DECISION-007`), devendo sempre consultar `docs/agent_context/` antes de iniciar qualquer análise, operar em `PLANNING ONLY` por padrão e pedir autorização explícita ao usuário toda vez antes de executar edições ou comandos:
- **`hep-coordinator`** (agente principal): coordenação científica, governança de decisões/campanhas, delegação e consulta ao Trello (escrita apenas sob autorização explícita).
- **`mc-generator-engineer`** (subagente; *`PLANNING ONLY` por padrão; executa apenas sob autorização explícita por etapa*): `mc_generation/` e `cmssw_simulation/`.
- **`event-mixing-specialist`** (subagente; *`PLANNING ONLY` por padrão; executa apenas sob autorização explícita por etapa*): `analysis/event_mixing/` e ponte `analysis/data_das/`.
- **`dps-stats-analyst`** (subagente; *`PLANNING ONLY` por padrão; executa apenas sob autorização explícita por etapa*): `analysis/common/`, `sigma_eff_prl/`, `dps_template_fit/`, `prd_observables/`, `prl_observables/`, `experimental/`.
- **`condor-ops-engineer`** (subagente; *`PLANNING ONLY` por padrão; executa apenas sob autorização explícita por etapa*): `batch/`, `config/`, scripts `.sh`/`.sub` e convenções EOS/AFS.
- **`qa-physics-auditor`** (subagente; *`PLANNING ONLY` por padrão; executa apenas sob autorização explícita por etapa*): `tests/` (níveis 1–9), auditorias físicas/estatísticas e gate de transição `legacy/`.
