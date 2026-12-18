#!/bin/bash
# =============================================================================
# run_gridpack_master_minlo.sh
# Gerenciador do pipeline de geracao de gridpack POWHEG MiNNLO para Z+jets.
#
# =============================================================================

set -e
set -o pipefail
 
# =============================================================================
# CONFIGURACAO
# =============================================================================
 
POWHEG_SRC="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src/genproductions/bin/Powheg"
CMSSW_SRC="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src"
 
MY_CARD="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/powheg/bin/Zj_MiNNLO_mumu_13TeV_prd.input"
TEMP_CARD="/tmp/Zj_MiNNLO_$(whoami)_compile.input"
LOG_DIR="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/powheg/output/logs/gridpack_minnlo"
 
# PROCESSO:
#   Stage 0 usa PROCESS_STAGE0 (com barra) para ativar o modo MiNNLO
#   Stages 1-9 usam PROCESS_STAGES (sem barra) — obrigatorio pelo script
PROCESS_STAGE0="Zj/ZjMiNNLO"
PROCESS_STAGES="Zj"
 
# Pasta de trabalho MiNNLO (separada da NLO Zj_prd)
FOLDER="Zj_prd_minnlo"
 
# EOS: subpasta separada para MiNNLO
EOS_GRIDPACK="root://eoscms.cern.ch//eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_POWHEG/Zjets/minnlo/gridpack"
EOS_GRIDPACK_FS="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_POWHEG/Zjets/minnlo/gridpack"
 
# =============================================================================
# FUNCOES AUXILIARES
# =============================================================================
 
setup_environment() {
    echo "=== Setup do ambiente CMSSW ==="
    echo "CMSSW src : $CMSSW_SRC"
    echo "POWHEG src: $POWHEG_SRC"
    echo "Pasta     : $FOLDER"
 
    source /cvmfs/cms.cern.ch/cmsset_default.sh
    export SCRAM_ARCH=el9_amd64_gcc12
    cd $CMSSW_SRC
    eval `scram runtime -sh`
    echo "CMSSW OK: $CMSSW_VERSION"
 
    cd $POWHEG_SRC
    echo "CWD: $(pwd)"
    mkdir -p $LOG_DIR
}
 
prepare_temp_card() {
    echo "=== Preparando steering card MiNNLO ==="
 
    if [ ! -f "$MY_CARD" ]; then
        echo "ERRO: card nao encontrado: $MY_CARD"
        exit 1
    fi
 
    if grep -q "\-\-" "$MY_CARD"; then
        echo "ERRO: card contem '--' que invalida o XML do LHE"
        grep -n "\-\-" "$MY_CARD"
        exit 1
    fi
 
    sed -e 's/NEVENTS/10/g' -e 's/SEED/1234/g' "$MY_CARD" > "$TEMP_CARD"
 
    echo "Card preparado: $TEMP_CARD"
    echo "Parametros criticos:"
    grep -E "^vdecaymode|^minlo|^minnlo|^lhans1|^bornktmin|^alphas_from_pdf" "$TEMP_CARD"
}
 
find_gridpack_tgz() {
    ls ${POWHEG_SRC}/${FOLDER}*.tgz 2>/dev/null | head -1
}
 
check_pwhg_main() {
    if [ ! -f "${POWHEG_SRC}/${FOLDER}/pwhg_main" ]; then
        echo "ERRO: pwhg_main nao encontrado em ${FOLDER}/"
        echo "Execute primeiro: bash $0 1"
        exit 1
    fi
    SIZE=$(ls -lh ${POWHEG_SRC}/${FOLDER}/pwhg_main | awk '{print $5}')
    N_SYM=$(nm "${POWHEG_SRC}/${FOLDER}/pwhg_main" 2>/dev/null \
        | grep -ic "hoppet\|minnlo" || echo 0)
    echo "pwhg_main: $SIZE | simbolos MiNNLO: $N_SYM"
    if [ "$N_SYM" -eq 0 ]; then
        echo "AVISO: nenhum simbolo MiNNLO encontrado — pode ser executavel NLO errado"
        echo "Se o tamanho for ~665 KB, refaca o passo 1."
    fi
}
 
# =============================================================================
# COMANDOS PRINCIPAIS
# =============================================================================
 
case "$1" in
 
# ---------------------------------------------------------------------------
# PASSO 1: Stage 0 — Compilar ZjMiNNLO
# Usa PROCESS_STAGE0 = "Zj/ZjMiNNLO" (com barra, ativa forMiNNLO=1)
# Output: Zj_prd_minnlo/pwhg_main (~1.8 MB, inclui hoppet)
# ---------------------------------------------------------------------------
1)
    setup_environment
    prepare_temp_card
 
    echo ""
    echo "=== PASSO 1: Stage 0 — Compilando ZjMiNNLO ==="
    echo "Processo stage 0: $PROCESS_STAGE0"
    echo ""
 
    python3 ./run_pwg_condor.py \
        -p 0 \
        -i "$TEMP_CARD" \
        -m "$PROCESS_STAGE0" \
        -f $FOLDER \
        -q longlunch \
        -d 1
 
    echo ""
    echo "=== VERIFICACAO ==="
    if [ -f "${FOLDER}/pwhg_main" ]; then
        check_pwhg_main
        echo "Proximo passo: bash $0 2"
    else
        echo "PENDENTE: job no Condor ainda rodando"
        echo "Verificar com: condor_q"
        echo "Quando terminar: bash $0 status"
    fi
    ;;
 
# ---------------------------------------------------------------------------
# PASSO 2: Stage 123 — Calcular grids MiNNLO
# Usa PROCESS_STAGES = "Zj" (SEM barra — obrigatorio para stages > 0)
# ---------------------------------------------------------------------------
2)
    setup_environment
    prepare_temp_card
 
    echo ""
    echo "=== PASSO 2: Stage 123 — Calculando grids MiNNLO ==="
    echo "Processo stages 1-3: $PROCESS_STAGES (sem barra, obrigatorio)"
    echo ""
 
    check_pwhg_main
 
    echo ""
    echo "Submetendo 10 jobs paralelos..."
    echo "Stage 1 e 2: longlunch | Stage 3 (merge): tomorrow"
    echo ""
 
    python3 ./run_pwg_parallel_condor.py \
        -i "$TEMP_CARD" \
        -p 123 \
        -m "$PROCESS_STAGES" \
        -f $FOLDER \
        -q 1:longlunch,2:longlunch,3:tomorrow \
        -j 10
 
    echo ""
    echo "=== JOBS SUBMETIDOS ==="
    echo "Monitorar com:"
    echo "  condor_q -dag"
    echo "  tail -f ${POWHEG_SRC}/${FOLDER}/*.dagman.out"
    echo "Quando terminar: bash $0 3"
    ;;
 
# ---------------------------------------------------------------------------
# PASSO 3: Stage 9 — Empacotar o tarball
# Usa PROCESS_STAGES = "Zj" (SEM barra)
# ---------------------------------------------------------------------------
3)
    setup_environment
    prepare_temp_card
 
    echo ""
    echo "=== PASSO 3: Stage 9 — Empacotando gridpack MiNNLO ==="
    echo "Processo stage 9: $PROCESS_STAGES (sem barra, obrigatorio)"
    echo ""
 
    if [ ! -f "${FOLDER}/pwhg_main" ]; then
        echo "ERRO: pwhg_main nao encontrado. Execute passo 1 primeiro."
        exit 1
    fi
 
    N_UBOUND=$(ls ${FOLDER}/pwgubound-00*.dat 2>/dev/null | wc -l)
    [ "$N_UBOUND" -eq 0 ] && { echo "ERRO: nenhum pwgubound-*.dat. Execute passo 2."; exit 1; }
    echo "OK: $N_UBOUND arquivos pwgubound"
 
    if [ ! -f "${FOLDER}/pwggrid.dat" ]; then
        echo "AVISO: pwggrid.dat ausente — stage 3 (merge) pode nao ter terminado"
        echo "Verificar: condor_q -dag"
        exit 1
    fi
    echo "OK: pwggrid.dat existe"
 
    python3 ./run_pwg_condor.py \
        -p 9 \
        -i "$TEMP_CARD" \
        -m "$PROCESS_STAGES" \
        -f $FOLDER \
        -d 1
 
    echo ""
    GRIDPACK=$(find_gridpack_tgz)
    if [ -n "$GRIDPACK" ]; then
        echo "OK: $(ls -lh $GRIDPACK)"
        echo "Proximo passo: bash $0 4"
    else
        echo "ERRO: tarball nao encontrado"
        ls ${POWHEG_SRC}/*.tgz 2>/dev/null | head -5
    fi
    ;;
 
# ---------------------------------------------------------------------------
# PASSO 4: Salvar no EOS
# ---------------------------------------------------------------------------
4)
    echo ""
    echo "=== PASSO 4: Salvando gridpack MiNNLO no EOS ==="
 
    GRIDPACK=$(find_gridpack_tgz)
    [ -z "$GRIDPACK" ] && { echo "ERRO: tarball nao encontrado. Execute passo 3."; exit 1; }
 
    echo "Local : $(ls -lh $GRIDPACK)"
    echo "EOS   : ${EOS_GRIDPACK}/Zj_MiNNLO_gridpack.tgz"
 
    xrdfs eoscms.cern.ch mkdir -p "$EOS_GRIDPACK_FS" 2>/dev/null || true
    xrdcp -f "$GRIDPACK" "${EOS_GRIDPACK}/Zj_MiNNLO_gridpack.tgz"
 
    EOS_SIZE=$(xrdfs eoscms.cern.ch stat "${EOS_GRIDPACK_FS}/Zj_MiNNLO_gridpack.tgz" \
        2>/dev/null | grep "Size:" | awk '{print $2}' || echo "0")
    LOCAL_SIZE=$(wc -c < "$GRIDPACK")
    echo "Tamanho local : $LOCAL_SIZE bytes"
    echo "Tamanho EOS   : $EOS_SIZE bytes"
 
    [ "$EOS_SIZE" -eq "$LOCAL_SIZE" ] 2>/dev/null \
        && echo "OK: upload confirmado. Proximo: bash $0 5" \
        || echo "AVISO: tamanhos divergem — verificar upload"
    ;;
 
# ---------------------------------------------------------------------------
# PASSO 5: Testar gridpack (10 eventos)
# ---------------------------------------------------------------------------
5)
    echo ""
    echo "=== PASSO 5: Testando gridpack MiNNLO ==="
 
    xrdfs eoscms.cern.ch stat "${EOS_GRIDPACK_FS}/Zj_MiNNLO_gridpack.tgz" &>/dev/null \
        || { echo "ERRO: gridpack nao no EOS. Execute passo 4."; exit 1; }
 
    TESTDIR="/tmp/test_minnlo_$(whoami)_$$"
    mkdir -p "$TESTDIR" && cd "$TESTDIR"
    echo "Pasta de teste: $TESTDIR"
 
    xrdcp -f "${EOS_GRIDPACK}/Zj_MiNNLO_gridpack.tgz" gridpack.tgz
    tar xzf gridpack.tgz && rm -f gridpack.tgz
    ls -lh | grep -v "^total"
 
    source /cvmfs/cms.cern.ch/cmsset_default.sh
    export SCRAM_ARCH=el9_amd64_gcc12
    cd $CMSSW_SRC && eval `scram runtime -sh` && cd "$TESTDIR"
 
    echo "Gerando 10 eventos MiNNLO..."
    ./runcmsgrid.sh 10 42 1
 
    echo ""
    echo "=== VERIFICACOES ==="
    [ -f "cmsgrid_final.lhe" ] || { echo "ERRO: LHE nao gerado!"; exit 1; }
    echo "OK: $(ls -lh cmsgrid_final.lhe | awk '{print $5}')"
 
    N=$(grep -c "</event>" cmsgrid_final.lhe)
    echo "OK: $N eventos"
 
    xmllint --stream --noout cmsgrid_final.lhe 2>&1
    [ $? -eq 0 ] && echo "OK: XML valido" || { echo "ERRO: XML invalido!"; exit 1; }
 
    echo ""
    echo "Estrutura do primeiro evento:"
    sed -n '/<event>/,/<\/event>/p' cmsgrid_final.lhe | head -15
 
    cd /tmp && rm -rf "$TESTDIR"
    echo ""
    echo "=== GRIDPACK MiNNLO OK ==="
    ;;
 
# ---------------------------------------------------------------------------
# STATUS
# ---------------------------------------------------------------------------
status)
    set +e
    set +o pipefail
    echo ""
    echo "=== STATUS PIPELINE MiNNLO ==="
 
    echo ""
    echo "--- Card MiNNLO ---"
    [ -f "$MY_CARD" ] && echo "OK: $MY_CARD" || echo "FALTANDO: $MY_CARD"
 
    echo ""
    echo "--- Passo 1: pwhg_main MiNNLO ---"
    if [ -f "${POWHEG_SRC}/${FOLDER}/pwhg_main" ]; then
        SIZE=$(ls -lh ${POWHEG_SRC}/${FOLDER}/pwhg_main | awk '{print $5}')
        N_SYM=$(nm "${POWHEG_SRC}/${FOLDER}/pwhg_main" 2>/dev/null \
            | grep -ic "hoppet\|minnlo" || echo 0)
        echo "OK: $SIZE | simbolos MiNNLO: $N_SYM"
        [ "$N_SYM" -eq 0 ] && echo "AVISO: pode ser executavel NLO errado"
    else
        echo "PENDENTE: ${FOLDER}/pwhg_main nao existe"
    fi
 
    echo ""
    echo "--- Passo 2: grids ---"
    N_G=$(ls ${POWHEG_SRC}/${FOLDER}/pwggrid-000*.dat 2>/dev/null | wc -l)
    N_U=$(ls ${POWHEG_SRC}/${FOLDER}/pwgubound-000*.dat 2>/dev/null | wc -l)
    echo "Grids: $N_G/10 | Bounds: $N_U/10"
    [ -f "${POWHEG_SRC}/${FOLDER}/pwggrid.dat" ]  && echo "OK: pwggrid.dat"  || echo "AVISO: pwggrid.dat ausente"
    [ -f "${POWHEG_SRC}/${FOLDER}/pwgubound.dat" ] && echo "OK: pwgubound.dat" || echo "AVISO: pwgubound.dat ausente"
 
    echo ""
    echo "--- Passo 3: tarball ---"
    GRIDPACK=$(find_gridpack_tgz)
    [ -n "$GRIDPACK" ] && echo "OK: $(ls -lh $GRIDPACK)" || echo "PENDENTE"
 
    echo ""
    echo "--- Passo 4: EOS ---"
    xrdfs eoscms.cern.ch stat "${EOS_GRIDPACK_FS}/Zj_MiNNLO_gridpack.tgz" &>/dev/null \
        && echo "OK: gridpack no EOS" || echo "PENDENTE"
 
    echo ""
    echo "--- Jobs Condor ativos ---"
    condor_q 2>/dev/null | tail -3
    echo ""
    ;;
 
# ---------------------------------------------------------------------------
# HELP
# ---------------------------------------------------------------------------
*)
    echo ""
    echo "run_gridpack_master_minnlo.sh — Pipeline POWHEG MiNNLO"
    echo ""
    echo "Uso: bash $0 <passo>"
    echo "  1  Stage 0: Compilar ZjMiNNLO com hoppet (~1-2h, longlunch)"
    echo "  2  Stage 123: Calcular grids MiNNLO (~4-8h, Condor)"
    echo "  3  Stage 9: Empacotar tarball"
    echo "  4  Salvar gridpack no EOS"
    echo "  5  Testar gridpack (10 eventos, valida XML)"
    echo "  status  Ver estado atual"
    echo ""
    echo "NOTA: Stage 0 usa '-m Zj/ZjMiNNLO' (com barra)"
    echo "      Stages 1-9 usam '-m Zj' (sem barra — obrigatorio)"
    echo ""
    echo "Pasta : ${POWHEG_SRC}/${FOLDER}/"
    echo "EOS   : ${EOS_GRIDPACK_FS}/"
    exit 1
    ;;
 
esac