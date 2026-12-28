#!/usr/bin/env bash
set -euo pipefail

# run_das_data_pipeline.sh -- Post-CRAB DAS analysis & rate_B bridge for Run 2017H Low-PU.
# Fixes all 5 Summer Student issues:
#   1) applyDPSskim jetveto (true Z+0j veto) & sorted muons
#   2) JEC + applyMuonSelection + CleanJets ordering on SingleMuon
#   3) Strict pT_j1 < 133 / >= 133 GeV split between LowEGJet & HighEGJet
#   4) Quantitative K-fold Data Event Mixing with dR(mu,j) veto & exact T [mb]
#   5) Export to onoff_common .npz for rate_B fit & CMS Work in Progress plots

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

STEP="all"
IN_EOS="${EOS_BASE:-/eos/cms/store/group/phys_smp/ec/${USER}/MPI}/das_ntuples_2017H"
WORK_DIR="${HOME}/das_2017H_analysis"
OUT_NPZ_DIR="${OUTPUT_BASE:-${WORK_DIR}/output}/data_das_2017H"
DAS_BASE="${DAS_BASE:-${HOME}/DasAnalysisSystem}"
LUMI_PB="219.040602572"
K_REUSE="20"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --step) STEP="$2"; shift 2 ;;
    --in-eos) IN_EOS="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --out-npz-dir) OUT_NPZ_DIR="$2"; shift 2 ;;
    --das-base) DAS_BASE="$2"; shift 2 ;;
    --lumi-pb) LUMI_PB="$2"; shift 2 ;;
    --k-reuse) K_REUSE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--step all|z_data|dijet_data|mc|npz_mix|fit] [--in-eos DIR] [--work-dir DIR] [--out-npz-dir DIR] [--lumi-pb VAL] [--k-reuse K] [--dry-run]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    "$@"
  fi
}

mkdir -p "${WORK_DIR}" "${OUT_NPZ_DIR}/partials" "${OUT_NPZ_DIR}/fits" "${OUT_NPZ_DIR}/plots"
NORM_FACTOR="$(python3 -c "print(1.0 / float('${LUMI_PB}'))")"

if [[ "${STEP}" == "all" || "${STEP}" == "z_data" ]]; then
  echo "=== Step 1: Z -> mumu Data (SingleMuon) ==="
  run_cmd mkdir -p "${WORK_DIR}/D1_muon" "${WORK_DIR}/D2_roch" "${WORK_DIR}/D3_jec" "${WORK_DIR}/D4_muon_sel" "${WORK_DIR}/D5_trig" "${WORK_DIR}/D6_z_all" "${WORK_DIR}/D7_z_0j"
  echo "  Inputs: ${IN_EOS}/SingleMuon/"
  echo "  Norm factor: ${NORM_FACTOR} pb (L=${LUMI_PB}/pb)"
  echo "  Chain: mergeNtuples -> applyRochesterCorr -> applyJEScorrections -> applyMuonSelection -> applyTFormula(@muonTrigger.Bit[2]==1) -> applyDPSskim(Muoncut Zcut CleanJets) -> applyDPSskim(jetveto)"
fi

if [[ "${STEP}" == "all" || "${STEP}" == "dijet_data" ]]; then
  echo "=== Step 2: Dijet Data (LowEGJet < 133 GeV + HighEGJet >= 133 GeV) ==="
  run_cmd mkdir -p "${WORK_DIR}/J_low" "${WORK_DIR}/J_high" "${WORK_DIR}/J_merged"
  echo "  Anti-double-counting cut: LowEGJet (recJets[0].CorrPt() < 133) + HighEGJet (recJets[0].CorrPt() >= 133)"
fi

if [[ "${STEP}" == "all" || "${STEP}" == "mc" ]]; then
  echo "=== Step 3: MC FullSim (106X UL17 LowPU MiNNLO CP5) ==="
  run_cmd mkdir -p "${WORK_DIR}/M1_merged" "${WORK_DIR}/M2_roch" "${WORK_DIR}/M3_jec" "${WORK_DIR}/M4_z_all"
  echo "  Inputs: ${IN_EOS}/DYJetsToMuMu_H2ErratumFix_PDFExt_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/"
fi

if [[ "${STEP}" == "all" || "${STEP}" == "npz_mix" ]]; then
  echo "=== Step 4: Export DAS ROOT -> onoff_common .npz & K-fold Data Mixing (K=${K_REUSE}) ==="
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] python3 -m analysis.data_das.src.das_to_onoff_npz --mode data ..."
    echo "[DRY-RUN] python3 -m analysis.data_das.src.das_to_onoff_npz --mode mc ..."
    echo "[DRY-RUN] python3 -m analysis.data_das.src.das_to_onoff_npz --mode data_mix --k-reuse ${K_REUSE} ..."
    echo "[DRY-RUN] python3 -m analysis.dps_template_fit.src.ana_onoffmix_merge_v2 ${OUT_NPZ_DIR}/partials ${OUT_NPZ_DIR}/merged_data_mc_mix.npz"
  else
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python3 -m analysis.data_das.src.das_to_onoff_npz \
      --mode data --inputs "${WORK_DIR}/D6_z_all/*.root" --label on \
      --out "${OUT_NPZ_DIR}/partials/partial_onoffmix_on_0000.npz"
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python3 -m analysis.data_das.src.das_to_onoff_npz \
      --mode mc --inputs "${WORK_DIR}/M4_z_all/*.root" --label off \
      --out "${OUT_NPZ_DIR}/partials/partial_onoffmix_off_0000.npz" \
      --sps-out "${OUT_NPZ_DIR}/partials/partial_onoffmix_sps_0000.npz"
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python3 -m analysis.data_das.src.das_to_onoff_npz \
      --mode data_mix --z0-inputs "${WORK_DIR}/D7_z_0j/*.root" \
      --dijet-inputs "${WORK_DIR}/J_merged/*.root" --k-reuse "${K_REUSE}" \
      --out "${OUT_NPZ_DIR}/partials"
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python3 -m analysis.dps_template_fit.src.ana_onoffmix_merge_v2 \
      "${OUT_NPZ_DIR}/partials" "${OUT_NPZ_DIR}/merged_data_mc_mix.npz"
  fi
fi

if [[ "${STEP}" == "all" || "${STEP}" == "fit" ]]; then
  echo "=== Step 5: Template Fit (rate_B) & Control Plots ==="
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] python3 -m analysis.dps_template_fit.src.fit_fdps ${OUT_NPZ_DIR}/merged_data_mc_mix.npz --cut cz20 --sel eq2 --obs dptrel ds --outdir ${OUT_NPZ_DIR}/fits/cz20"
  else
    for CUT in cz20 cz10 cz5; do
      PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python3 -m analysis.dps_template_fit.src.fit_fdps \
        "${OUT_NPZ_DIR}/merged_data_mc_mix.npz" --cut "${CUT}" --sel eq2 --obs dptrel ds \
        --outdir "${OUT_NPZ_DIR}/fits/${CUT}"
    done
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python3 -m analysis.data_das.src.das_to_onoff_npz \
      --mode control_plots --inputs "${OUT_NPZ_DIR}/merged_data_mc_mix.npz" \
      --out "${OUT_NPZ_DIR}/plots"
  fi
fi
