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
DAS_BASE="${DAS_BASE:-${HOME}/DasAnalysisSystem}"
IN_EOS="${EOS_BASE:-/eos/cms/store/group/phys_smp/ec/${USER}/MPI}/das_ntuples_2017H"
WORK_DIR="${RESULTS_EOS_BASE:-/eos/user/${USER:0:1}/${USER}/mestrado/MPI}/das_2017H_work"
OUT_NPZ_DIR="${OUTPUT_BASE:-${WORK_DIR}/output}/data_das_2017H"
LUMI_PB="219.040602572"
K_REUSE="20"
N_JOBS="16"
DRY_RUN=0
KEEP_INTERMEDIATE=0
ONLY_NPV1=0

JEC_JSON_DATA="/eos/cms/store/group/phys_smp/ec/DAS/0047/info/Summer20UL17_RunH_V5_DATA_AK4PFchs.json"
JEC_CAMP_DATA="Summer20UL17_RunH"
JEC_JSON_MC="${DAS_BASE}/tables/jsonpog-integration/POG/JME/2017_UL/jet_jerc.json.gz"
JEC_CAMP_MC="Summer19UL17_V5_MC"
ROCCO_TXT="${DAS_BASE}/tables/Rochester/RoccoR2017UL.txt"
MUON_TRIG_EXPR="@muonTrigger.Bit[2] == 1"
MUON_ID_DATA="/dev/null:NUM_TightID_DEN_TrackerMuons"
MUON_ISO_DATA="/dev/null:NUM_TightRelIso_DEN_TightIDandIPCut"
MUON_ID_MC="${DAS_BASE}/tables/jsonpog-integration/POG/MUO/2017_UL/muon_Z.json.gz:NUM_TightID_DEN_TrackerMuons"
MUON_ISO_MC="${DAS_BASE}/tables/jsonpog-integration/POG/MUO/2017_UL/muon_Z.json.gz:NUM_TightRelIso_DEN_TightIDandIPCut"

LOW_LUMI="${DAS_BASE}/tables/triggers/lumi/2017/HLT_HIAK4PFJet.info"
LOW_TURNONS=""
LOW_EFF=""
HIGH_LUMI="${DAS_BASE}/tables/triggers/lumi/2017/HLT_HIAK4PFJet.info"
HIGH_TURNONS=""
HIGH_EFF=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --step) STEP="$2"; shift 2 ;;
    --in-eos) IN_EOS="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --out-npz-dir) OUT_NPZ_DIR="$2"; shift 2 ;;
    --das-base) DAS_BASE="$2"; shift 2 ;;
    --lumi-pb) LUMI_PB="$2"; shift 2 ;;
    --k-reuse) K_REUSE="$2"; shift 2 ;;
    --n-jobs) N_JOBS="$2"; shift 2 ;;
    --jec-json) JEC_JSON_DATA="$2"; JEC_JSON_MC="$2"; shift 2 ;;
    --jec-json-data) JEC_JSON_DATA="$2"; shift 2 ;;
    --jec-json-mc) JEC_JSON_MC="$2"; shift 2 ;;
    --jec-camp-data) JEC_CAMP_DATA="$2"; shift 2 ;;
    --jec-camp-mc) JEC_CAMP_MC="$2"; shift 2 ;;
    --rocco) ROCCO_TXT="$2"; shift 2 ;;
    --muon-trig-expr) MUON_TRIG_EXPR="$2"; shift 2 ;;
    --muon-id-sf) MUON_ID_MC="$2"; shift 2 ;;
    --muon-iso-sf) MUON_ISO_MC="$2"; shift 2 ;;
    --low-lumi) LOW_LUMI="$2"; shift 2 ;;
    --low-turnons) LOW_TURNONS="$2"; shift 2 ;;
    --low-eff) LOW_EFF="$2"; shift 2 ;;
    --high-lumi) HIGH_LUMI="$2"; shift 2 ;;
    --high-turnons) HIGH_TURNONS="$2"; shift 2 ;;
    --high-eff) HIGH_EFF="$2"; shift 2 ;;
    --keep-intermediate) KEEP_INTERMEDIATE=1; shift ;;
    --only-npv1) ONLY_NPV1=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--step all|z_data|dijet_data|mc|npz_mix|fit] [--in-eos DIR] [--work-dir DIR] [--out-npz-dir DIR] [--jec-camp-data NAME] [--jec-camp-mc NAME] [--k-reuse K] [--n-jobs N] [--keep-intermediate] [--only-npv1] [--dry-run]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

run_das() {
  local cmd="$1"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN DAS] ${cmd}"
  else
    env -i HOME="$HOME" USER="$USER" PATH="/usr/local/bin:/usr/bin:/bin" \
      TERM="${TERM:-xterm}" KRB5CCNAME="${KRB5CCNAME:-}" \
      bash -lc "cd '${DAS_BASE}' && source tools/setup.sh >/dev/null 2>&1 && ${cmd}"
  fi
}

cleanup_dir() {
  local target="$1"
  if [[ "${KEEP_INTERMEDIATE}" -eq 1 ]]; then
    return 0
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN CLEAN] rm -rf '${target}'"
  else
    rm -rf "${target}"
  fi
}

find_latest_crab_dir() {
  local pd="$1"
  local latest=""
  latest="$(ls -1dt "${IN_EOS}/${pd}"/*/*/0000 2>/dev/null | head -n 1 || true)"
  echo "${latest}"
}

mkdir -p "${WORK_DIR}" "${OUT_NPZ_DIR}/partials" "${OUT_NPZ_DIR}/fits" "${OUT_NPZ_DIR}/plots"

if [[ "${STEP}" == "all" || "${STEP}" == "z_data" ]]; then
  echo "=== Step 1: Z -> mumu Data (SingleMuon) ==="
  SM_DIR="$(find_latest_crab_dir SingleMuon)"
  if [[ -z "${SM_DIR}" && "${DRY_RUN}" -eq 0 ]]; then
    echo "ERROR: No SingleMuon CRAB directory found under ${IN_EOS}/SingleMuon" >&2
    exit 1
  fi
  SM_DIR="${SM_DIR:-${IN_EOS}/SingleMuon/LATEST/0000}"
  mkdir -p "${WORK_DIR}/D1_muon" "${WORK_DIR}/D2_preskim" "${WORK_DIR}/D3_roch" \
           "${WORK_DIR}/D4_jec" "${WORK_DIR}/D5_muid" "${WORK_DIR}/D6_muiso" \
           "${WORK_DIR}/D7_z_all" "${WORK_DIR}/D8_z_0j"
  run_das "parallel -j${N_JOBS} mergeNtuples '${SM_DIR}' '${WORK_DIR}/D1_muon' /dev/null /dev/null -f"
  run_das "parallel -j${N_JOBS} applyTFormula '${WORK_DIR}/D1_muon' '${WORK_DIR}/D2_preskim' '${MUON_TRIG_EXPR} && @recMuons.size() >= 2' -f"
  cleanup_dir "${WORK_DIR}/D1_muon"
  run_das "parallel -j${N_JOBS} applyRochesterCorr '${WORK_DIR}/D2_preskim' '${WORK_DIR}/D3_roch' '${ROCCO_TXT}' 0 -f"
  cleanup_dir "${WORK_DIR}/D2_preskim"
  run_das "parallel -j${N_JOBS} applyJEScorrections '${WORK_DIR}/D3_roch' '${WORK_DIR}/D4_jec' '${JEC_JSON_DATA}' '${JEC_CAMP_DATA}' -f"
  cleanup_dir "${WORK_DIR}/D3_roch"
  run_das "parallel -j${N_JOBS} applyMuonSelection '${WORK_DIR}/D4_jec' '${WORK_DIR}/D5_muid' '${MUON_ID_DATA}' -f"
  cleanup_dir "${WORK_DIR}/D4_jec"
  run_das "parallel -j${N_JOBS} applyMuonSelection '${WORK_DIR}/D5_muid' '${WORK_DIR}/D6_muiso' '${MUON_ISO_DATA}' -f"
  cleanup_dir "${WORK_DIR}/D5_muid"
  run_das "parallel -j${N_JOBS} applyDPSskim '${WORK_DIR}/D6_muiso' '${WORK_DIR}/D7_z_all' Muoncut Zcut CleanJets -f"
  cleanup_dir "${WORK_DIR}/D6_muiso"
  run_das "parallel -j${N_JOBS} applyDPSskim '${WORK_DIR}/D7_z_all' '${WORK_DIR}/D8_z_0j' jetveto -f"
fi

if [[ "${STEP}" == "all" || "${STEP}" == "dijet_data" ]]; then
  echo "=== Step 2: Dijet Data (LowEGJet < 133 GeV + HighEGJet >= 133 GeV) ==="
  LOW_DIR="$(find_latest_crab_dir LowEGJet)"
  HIGH_DIR="$(find_latest_crab_dir HighEGJet)"
  if [[ ( -z "${LOW_DIR}" || -z "${HIGH_DIR}" ) && "${DRY_RUN}" -eq 0 ]]; then
    echo "ERROR: LowEGJet or HighEGJet CRAB directory missing under ${IN_EOS}" >&2
    exit 1
  fi
  LOW_DIR="${LOW_DIR:-${IN_EOS}/LowEGJet/LATEST/0000}"
  HIGH_DIR="${HIGH_DIR:-${IN_EOS}/HighEGJet/LATEST/0000}"
  mkdir -p "${WORK_DIR}/J_low_merge" "${WORK_DIR}/J_low_jec" "${WORK_DIR}/J_low_curves" \
           "${WORK_DIR}/J_low_norm" "${WORK_DIR}/J_low_cut" \
           "${WORK_DIR}/J_high_merge" "${WORK_DIR}/J_high_jec" "${WORK_DIR}/J_high_curves" \
           "${WORK_DIR}/J_high_norm" "${WORK_DIR}/J_high_cut" "${WORK_DIR}/J_merged"

  run_das "parallel -j${N_JOBS} mergeNtuples '${LOW_DIR}' '${WORK_DIR}/J_low_merge' /dev/null /dev/null -f"
  run_das "parallel -j${N_JOBS} applyJEScorrections '${WORK_DIR}/J_low_merge' '${WORK_DIR}/J_low_jec' '${JEC_JSON_DATA}' '${JEC_CAMP_DATA}' -f"
  cleanup_dir "${WORK_DIR}/J_low_merge"
  if [[ -z "${LOW_TURNONS}" || -z "${LOW_EFF}" ]]; then
    LOW_TURNONS="${WORK_DIR}/J_low_turnons.txt"
    LOW_EFF="${WORK_DIR}/J_low_efficiency.root"
    run_das "parallel -j${N_JOBS} getTriggerCurves '${WORK_DIR}/J_low_jec' '${WORK_DIR}/J_low_curves' '${LOW_LUMI}' true"
    run_das "hadd -f '${WORK_DIR}/J_low_curves.root' '${WORK_DIR}/J_low_curves/'*.root"
    run_das "getTriggerTurnons '${WORK_DIR}/J_low_curves.root' '${LOW_EFF}' '${LOW_TURNONS}' 2017 '${LOW_LUMI}'"
    cleanup_dir "${WORK_DIR}/J_low_curves"
  fi
  run_das "parallel -j${N_JOBS} applyDataNormalisation '${WORK_DIR}/J_low_jec' '${WORK_DIR}/J_low_norm' '${LOW_LUMI}' '${LOW_TURNONS}' '${LOW_EFF}' pt lumi -f"
  cleanup_dir "${WORK_DIR}/J_low_jec"
  run_das "parallel -j${N_JOBS} applyTFormula '${WORK_DIR}/J_low_norm' '${WORK_DIR}/J_low_cut' '@recJets.size() >= 2 && @recJets.at(0).CorrPt() < 133.0' -f"
  cleanup_dir "${WORK_DIR}/J_low_norm"

  run_das "parallel -j${N_JOBS} mergeNtuples '${HIGH_DIR}' '${WORK_DIR}/J_high_merge' /dev/null /dev/null -f"
  run_das "parallel -j${N_JOBS} applyJEScorrections '${WORK_DIR}/J_high_merge' '${WORK_DIR}/J_high_jec' '${JEC_JSON_DATA}' '${JEC_CAMP_DATA}' -f"
  cleanup_dir "${WORK_DIR}/J_high_merge"
  if [[ -z "${HIGH_TURNONS}" || -z "${HIGH_EFF}" ]]; then
    HIGH_TURNONS="${WORK_DIR}/J_high_turnons.txt"
    HIGH_EFF="${WORK_DIR}/J_high_efficiency.root"
    run_das "parallel -j${N_JOBS} getTriggerCurves '${WORK_DIR}/J_high_jec' '${WORK_DIR}/J_high_curves' '${HIGH_LUMI}' true"
    run_das "hadd -f '${WORK_DIR}/J_high_curves.root' '${WORK_DIR}/J_high_curves/'*.root"
    run_das "getTriggerTurnons '${WORK_DIR}/J_high_curves.root' '${HIGH_EFF}' '${HIGH_TURNONS}' 2017 '${HIGH_LUMI}'"
    cleanup_dir "${WORK_DIR}/J_high_curves"
  fi
  run_das "parallel -j${N_JOBS} applyDataNormalisation '${WORK_DIR}/J_high_jec' '${WORK_DIR}/J_high_norm' '${HIGH_LUMI}' '${HIGH_TURNONS}' '${HIGH_EFF}' pt lumi -f"
  cleanup_dir "${WORK_DIR}/J_high_jec"
  run_das "parallel -j${N_JOBS} applyTFormula '${WORK_DIR}/J_high_norm' '${WORK_DIR}/J_high_cut' '@recJets.size() >= 2 && @recJets.at(0).CorrPt() >= 133.0' -f"
  cleanup_dir "${WORK_DIR}/J_high_norm"

  run_das "hadd -f '${WORK_DIR}/J_merged/dijet_raw.root' '${WORK_DIR}/J_low_cut/'*.root '${WORK_DIR}/J_high_cut/'*.root"
  cleanup_dir "${WORK_DIR}/J_low_cut"
  cleanup_dir "${WORK_DIR}/J_high_cut"
  run_das "applyTFormula '${WORK_DIR}/J_merged/dijet_raw.root' '${WORK_DIR}/J_merged/dijet_clean.root' '@recMuons.size() == 0 || @recMuons.at(0).CorrPt() < 20.0' -f"
  if [[ "${KEEP_INTERMEDIATE}" -eq 0 && "${DRY_RUN}" -eq 0 ]]; then
    rm -f "${WORK_DIR}/J_merged/dijet_raw.root"
  fi
fi

if [[ "${STEP}" == "all" || "${STEP}" == "mc" ]]; then
  echo "=== Step 3: MC FullSim (106X UL17 LowPU MiNNLO CP5) ==="
  MC_DIR="$(find_latest_crab_dir DYJetsToMuMu_H2ErratumFix_PDFExt_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos)"
  if [[ -z "${MC_DIR}" && "${DRY_RUN}" -eq 0 ]]; then
    echo "ERROR: No MC CRAB directory found under ${IN_EOS}" >&2
    exit 1
  fi
  MC_DIR="${MC_DIR:-${IN_EOS}/DYJetsToMuMu_H2ErratumFix_PDFExt_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/LATEST/0000}"
  mkdir -p "${WORK_DIR}/M1_merged" "${WORK_DIR}/M2_roch" "${WORK_DIR}/M3_jec" \
           "${WORK_DIR}/M4_muid" "${WORK_DIR}/M5_muiso" "${WORK_DIR}/M6_z_all"
  run_das "parallel -j${N_JOBS} mergeNtuples '${MC_DIR}' '${WORK_DIR}/M1_merged' /dev/null /dev/null -f"
  run_das "parallel -j${N_JOBS} applyRochesterCorr '${WORK_DIR}/M1_merged' '${WORK_DIR}/M2_roch' '${ROCCO_TXT}' 0 -f"
  cleanup_dir "${WORK_DIR}/M1_merged"
  run_das "parallel -j${N_JOBS} applyJEScorrections '${WORK_DIR}/M2_roch' '${WORK_DIR}/M3_jec' '${JEC_JSON_MC}' '${JEC_CAMP_MC}' -f"
  cleanup_dir "${WORK_DIR}/M2_roch"
  run_das "parallel -j${N_JOBS} applyMuonSelection '${WORK_DIR}/M3_jec' '${WORK_DIR}/M4_muid' '${MUON_ID_MC}' -f"
  cleanup_dir "${WORK_DIR}/M3_jec"
  run_das "parallel -j${N_JOBS} applyMuonSelection '${WORK_DIR}/M4_muid' '${WORK_DIR}/M5_muiso' '${MUON_ISO_MC}' -f"
  cleanup_dir "${WORK_DIR}/M4_muid"
  run_das "parallel -j${N_JOBS} applyDPSskim '${WORK_DIR}/M5_muiso' '${WORK_DIR}/M6_z_all' Muoncut Zcut CleanJets -f"
  cleanup_dir "${WORK_DIR}/M5_muiso"
fi

if [[ "${STEP}" == "all" || "${STEP}" == "npz_mix" ]]; then
  echo "=== Step 4: Export DAS ROOT -> onoff_common .npz & K-fold Data Mixing (K=${K_REUSE}) ==="
  NPV_FLAG=""
  if [[ "${ONLY_NPV1}" -eq 1 ]]; then
    NPV_FLAG="--only-npv1"
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN DAS] python3 -m analysis.data_das.src.das_to_onoff_npz --mode data ${NPV_FLAG} (per file in D7_z_all)"
    echo "[DRY-RUN DAS] python3 -m analysis.data_das.src.das_to_onoff_npz --mode mc ${NPV_FLAG} --sps-out ... (per file in M6_z_all)"
    echo "[DRY-RUN DAS] python3 -m analysis.data_das.src.das_to_onoff_npz --mode data_mix ${NPV_FLAG} --z0-inputs ${WORK_DIR}/D7_z_all/*.root --k-reuse ${K_REUSE}"
    echo "[DRY-RUN] python3 -m analysis.dps_template_fit.src.ana_onoffmix_merge_v2 ${OUT_NPZ_DIR}/partials ${OUT_NPZ_DIR}/merged_data_mc_mix.npz"
  else
    idx=0
    for f in "${WORK_DIR}/D7_z_all/"*.root; do
      [ -e "$f" ] || continue
      tag="$(printf "%04d" "${idx}")"
      run_das "PYTHONPATH='${REPO_ROOT}':\"\${PYTHONPATH:-}\" python3 -m analysis.data_das.src.das_to_onoff_npz --mode data ${NPV_FLAG} --inputs '$f' --label on --job-id '${idx}' --out '${OUT_NPZ_DIR}/partials/partial_onoffmix_on_${tag}.npz'"
      idx=$((idx + 1))
    done
    idx=0
    for f in "${WORK_DIR}/M6_z_all/"*.root; do
      [ -e "$f" ] || continue
      tag="$(printf "%04d" "${idx}")"
      run_das "PYTHONPATH='${REPO_ROOT}':\"\${PYTHONPATH:-}\" python3 -m analysis.data_das.src.das_to_onoff_npz --mode mc ${NPV_FLAG} --inputs '$f' --label off --job-id '${idx}' --out '${OUT_NPZ_DIR}/partials/partial_onoffmix_off_${tag}.npz' --sps-out '${OUT_NPZ_DIR}/partials/partial_onoffmix_sps_${tag}.npz'"
      idx=$((idx + 1))
    done
    run_das "PYTHONPATH='${REPO_ROOT}':\"\${PYTHONPATH:-}\" python3 -m analysis.data_das.src.das_to_onoff_npz --mode data_mix ${NPV_FLAG} --z0-inputs '${WORK_DIR}/D7_z_all/*.root' --dijet-inputs '${WORK_DIR}/J_merged/dijet_clean.root' --k-reuse '${K_REUSE}' --n-blocks 20 --out '${OUT_NPZ_DIR}/partials'"
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python3 -m analysis.dps_template_fit.src.ana_onoffmix_merge_v2 \
      "${OUT_NPZ_DIR}/partials" "${OUT_NPZ_DIR}/merged_data_mc_mix.npz"
  fi
fi

if [[ "${STEP}" == "all" || "${STEP}" == "fit" ]]; then
  echo "=== Step 5: Template Fit (rate_B) & Control Plots ==="
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] python3 -m analysis.dps_template_fit.src.fit_fdps ${OUT_NPZ_DIR}/merged_data_mc_mix.npz --cut cz20 --sel eq2 --obs dptrel ds --outdir ${OUT_NPZ_DIR}/fits/cz20"
    echo "[DRY-RUN] python3 -m analysis.data_das.src.das_to_onoff_npz --mode control_plots --inputs ${OUT_NPZ_DIR}/merged_data_mc_mix.npz --out ${OUT_NPZ_DIR}/plots"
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
