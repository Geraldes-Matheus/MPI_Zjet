#!/bin/bash
# run_merge_prl.sh
# Uso: run_merge_prl.sh [onoff|mix]      (default: onoff)
#   onoff -> ana_zjets_PRL_merge.py       (partial_prl_on_* / off_*)
#   mix   -> ana_zjets_PRL_merge_mix.py   (on + off + mix)

set -e

MODE="${1:-onoff}"

# =============================================================================
# CONFIGURAÇÃO
# =============================================================================
PARTIAL_DIR="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/py8only_prl"
#PARTIAL_DIR="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_PRL"
PARTIAL_DIR_MIX="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_PRL_mix"
#OUTPUT_DIR="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/results/figures/prl/pythia8only"
OUTPUT_DIR="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/results/figures/prl/mix"
LOG_DIR="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/results/logs"
DEBUG_LOG="${LOG_DIR}/merge_${MODE}_debug_$(date +%Y%m%d_%H%M%S).log"

if [ "$MODE" = "onoff" ]; then
    MERGE_SCRIPT="ana_zjets_PRL_merge.py"
    MERGE_ARGS=("$PARTIAL_DIR")
    PLOT_GLOB="PYPH_Zj_[!M]*.png"
    DEST_DIR="$OUTPUT_DIR"
    EXPECTED_PLOTS=(
        "PYPH_Zj_Fig2_Profile.png"
        "PYPH_Zj_Fig3_Cumulative.png"
        "PYPH_Zj_Fig4_r15_2.png"
        "PYPH_Zj_Fig5_DeltaPhi.png"
        "PYPH_Zj_Fig6_PRL_stacked.png"
        "PYPH_Zj_Fig7_PRL_stacked_highpt.png"
    )
elif [ "$MODE" = "mix" ]; then
    MERGE_SCRIPT="ana_zjets_PRL_merge_mix.py"
    MERGE_ARGS=("$PARTIAL_DIR" "$PARTIAL_DIR_MIX")
    PLOT_GLOB="PYPH_Zj_MIX_*.png"
    DEST_DIR="$OUTPUT_DIR/mix"
    EXPECTED_PLOTS=(
        "PYPH_Zj_MIX_Fig2_Profile.png"
        "PYPH_Zj_MIX_Fig3_Cumulative_Closure.png"
        "PYPH_Zj_MIX_Fig4_r15_2.png"
        "PYPH_Zj_MIX_Fig6_DeltaPhi_HS.png"
    )
else
    echo "ERRO: modo inválido '$MODE'. Use 'onoff' ou 'mix'."
    exit 1
fi

echo "===== PRL MERGE START (mode: $MODE) ====="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Partial dir: $PARTIAL_DIR"
[ "$MODE" = "mix" ] && echo "Mix dir:     $PARTIAL_DIR_MIX"
echo "Output dir:  $DEST_DIR"

# =============================================================================
# AMBIENTE LCG
# =============================================================================
echo "--- Setup LCG ---"
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=$PYTHONPATH:/eos/user/m/mgeralde/python_libs
python3 -c "import numpy, matplotlib; print('imports OK')"

# =============================================================================
# PRE-CHECKS
# =============================================================================
if [ ! -f "$MERGE_SCRIPT" ]; then
    echo "ERRO: script de merge não encontrado: $MERGE_SCRIPT"
    exit 1
fi
if [ ! -d "$PARTIAL_DIR" ]; then
    echo "ERRO: diretório de partials não existe: $PARTIAL_DIR"
    exit 1
fi

n_on=$(ls "${PARTIAL_DIR}"/partial_prl_on_*.npz 2>/dev/null | wc -l)
n_off=$(ls "${PARTIAL_DIR}"/partial_prl_off_*.npz 2>/dev/null | wc -l)
echo "Encontrados: on=$n_on  off=$n_off"
if [ "$n_on" -eq 0 ] || [ "$n_off" -eq 0 ]; then
    echo "ERRO: faltam partials on/off em $PARTIAL_DIR"
    exit 1
fi

if [ "$MODE" = "mix" ]; then
    n_mix=$(ls "${PARTIAL_DIR_MIX}"/partial_prl_mix_*.npz 2>/dev/null | wc -l)
    echo "Encontrados: mix=$n_mix"
    if [ "$n_mix" -eq 0 ]; then
        echo "ERRO: nenhum partial_prl_mix_*.npz em $PARTIAL_DIR_MIX"
        exit 1
    fi
fi

# =============================================================================
# EXECUTA O MERGE
# =============================================================================
echo "--- Executando merge ---"
mkdir -p "$LOG_DIR"
python3 "$MERGE_SCRIPT" "${MERGE_ARGS[@]}" 2>&1 | tee "$DEBUG_LOG"
merge_exit=${PIPESTATUS[0]}

if [ "$merge_exit" -ne 0 ]; then
    echo "ERRO: merge script falhou (exit code $merge_exit)"
    echo "Veja o log em: $DEBUG_LOG"
    exit 1
fi
echo "Debug log salvo em: $DEBUG_LOG"

# =============================================================================
# VERIFICA OS PLOTS ESPERADOS
# =============================================================================
echo "--- Verificando plots gerados ---"
missing=0
for f in "${EXPECTED_PLOTS[@]}"; do
    if [ ! -f "$f" ]; then
        echo "  ✗ FALTANDO: $f"
        missing=$((missing + 1))
    else
        echo "  ✓ $f"
    fi
done
if [ "$missing" -gt 0 ]; then
    echo "ERRO: $missing plot(s) esperado(s) não foi(ram) gerado(s)."
    exit 1
fi

# =============================================================================
# COPIA PARA O DESTINO FINAL
# =============================================================================
echo "--- Copiando para $DEST_DIR ---"
mkdir -p "$DEST_DIR"
cp ${PLOT_GLOB} "$DEST_DIR/"
echo "Salvos em $DEST_DIR/"

rm -f ${PLOT_GLOB}

echo ""
echo "========== MERGE CONCLUÍDO =========="
echo "Date: $(date)"
echo "Debug log: $DEBUG_LOG"