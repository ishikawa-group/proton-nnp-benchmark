#!/bin/bash
#$ -cwd
#$ -l cpu_8=1
#$ -l h_rt=10:00:00
#$ -N gpumdkit_analysis

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${SGE_O_WORKDIR:-$PWD}"
RESULTS_ROOT="${RESULTS_ROOT:-$WORK_DIR/results}"

FOLDER_NAME="${1:-${RUN_TAG:-md1}}"
TEMP_PLOT_SET="${TEMP_PLOT_SET:-msd msd_all msd_conv sdc thermo}"
GLOBAL_PLOT_SET="${GLOBAL_PLOT_SET:-arrhenius_d arrhenius_sigma}"
GPUMDKIT_ARGS="${GPUMDKIT_ARGS:-}"
GPUMDKIT_REPO_URL="${GPUMDKIT_REPO_URL:-https://github.com/zhyan0603/GPUMDkit.git}"
GPUMDKIT_BRANCH="${GPUMDKIT_BRANCH:-main}"

if [[ "$FOLDER_NAME" = /* ]]; then
    TARGET_FOLDER="$FOLDER_NAME"
else
    TARGET_FOLDER="$RESULTS_ROOT/$FOLDER_NAME"
fi

if [ ! -d "$TARGET_FOLDER" ]; then
    echo "[ERROR] Target folder not found: $TARGET_FOLDER"
    echo "[USAGE] qsub -g tga-ishikawalab run_gpumdkit_analysis.sh [run_tag_or_abs_path]"
    echo "[USAGE] RESULTS_ROOT=/abs/path qsub -g tga-ishikawalab run_gpumdkit_analysis.sh [run_tag_or_abs_path]"
    echo "[EXAMPLE] qsub -g tga-ishikawalab run_gpumdkit_analysis.sh md1"
    exit 1
fi
PLOTS_ROOT="$TARGET_FOLDER/gpumdkit_plots"
mkdir -p "$PLOTS_ROOT"

TMP_DIR=""
cleanup() {
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}
trap cleanup EXIT

# Auto setup GPUMDkit:
# 1) user-provided GPUMDKIT_BIN
# 2) local tools/GPUMDkit
# 3) temporary git clone
GPUMDKIT_BIN="${GPUMDKIT_BIN:-}"
if [ -n "$GPUMDKIT_BIN" ] && [ -x "$GPUMDKIT_BIN" ]; then
    :
elif [ -x "$WORK_DIR/tools/GPUMDkit/gpumdkit.sh" ]; then
    GPUMDKIT_BIN="$WORK_DIR/tools/GPUMDkit/gpumdkit.sh"
elif command -v gpumdkit.sh >/dev/null 2>&1; then
    GPUMDKIT_BIN="$(command -v gpumdkit.sh)"
else
    TMP_DIR="$(mktemp -d -p "$TARGET_FOLDER" gpumdkit_XXXXXX)"
    echo "[INFO] Cloning GPUMDkit into: $TMP_DIR"
    git clone --depth 1 -b "$GPUMDKIT_BRANCH" "$GPUMDKIT_REPO_URL" "$TMP_DIR/GPUMDkit"
    GPUMDKIT_BIN="$TMP_DIR/GPUMDkit/gpumdkit.sh"
fi

if [ ! -x "$GPUMDKIT_BIN" ]; then
    echo "[ERROR] gpumdkit.sh not found or not executable: $GPUMDKIT_BIN"
    exit 1
fi

if [ -z "${GPUMD_path:-}" ]; then
    export GPUMD_path="${GPUMD_ROOT:-$WORK_DIR}"
fi

if [ -z "${GPUMDkit_path:-}" ]; then
    if [ -d "$WORK_DIR/tools/GPUMDkit" ]; then
        export GPUMDkit_path="$WORK_DIR/tools/GPUMDkit"
    elif [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR/GPUMDkit" ]; then
        export GPUMDkit_path="$TMP_DIR/GPUMDkit"
    fi
fi

echo "[INFO] Analyzing folder: $FOLDER_NAME"
echo "[INFO] Work dir      : $WORK_DIR"
echo "[INFO] Script dir    : $SCRIPT_DIR"
echo "[INFO] Target folder  : $TARGET_FOLDER"
echo "[INFO] GPUMDkit    : $GPUMDKIT_BIN"
echo "[INFO] GPUMD_path   : ${GPUMD_path:-<unset>}"
echo "[INFO] GPUMDkit_path: ${GPUMDkit_path:-<unset>}"
if [ -n "$GPUMDKIT_ARGS" ]; then
    echo "[INFO] Mode        : custom args"
    echo "[INFO] Args        : $GPUMDKIT_ARGS"
else
    echo "[INFO] Mode           : benchmark defaults"
    echo "[INFO] Temp plot set  : $TEMP_PLOT_SET"
    echo "[INFO] Global plot set: $GLOBAL_PLOT_SET"
fi
echo "[INFO] Plots root  : $PLOTS_ROOT"

collect_images() {
    local src_dir="$1"
    local dst_dir="$2"
    shopt -s nullglob
    for img in "$src_dir"/*.png "$src_dir"/*.pdf "$src_dir"/*.svg; do
        [ -f "$img" ] || continue
        mv -f "$img" "$dst_dir/"
    done
    shopt -u nullglob
}

shopt -s nullglob
TEMP_DIRS=("$TARGET_FOLDER"/T*K)
if [ ${#TEMP_DIRS[@]} -eq 0 ]; then
    echo "[ERROR] No temperature directories found under: $TARGET_FOLDER"
    exit 1
fi

# Analyze each temperature directory.
# Prefer <TxxxK>/msd if present; otherwise analyze directly in <TxxxK>.
for temp_dir in "${TEMP_DIRS[@]}"; do
    [ -d "$temp_dir" ] || continue
    temp_name="$(basename "$temp_dir")"
    temp_value="${temp_name#T}"
    temp_value="${temp_value%K}"
    analysis_dir="$temp_dir"
    if [ -d "$temp_dir/msd" ]; then
        analysis_dir="$temp_dir/msd"
    fi

    echo "[RUN ] $temp_name"

    if [ -n "$GPUMDKIT_ARGS" ]; then
        # shellcheck disable=SC2206
        ARGS=( $GPUMDKIT_ARGS )
        if ! (
            cd "$analysis_dir"
            "$GPUMDKIT_BIN" "${ARGS[@]}" > gpumdkit.log 2>&1
        ); then
            echo "[WARN] custom args failed in $temp_name, see $analysis_dir/gpumdkit.log"
        fi
        mv "$analysis_dir"/gpumdkit*.log "$PLOTS_ROOT/" 2>/dev/null || true
        collect_images "$analysis_dir" "$PLOTS_ROOT"
    else
        for plot_item in $TEMP_PLOT_SET; do
            if ! (
                cd "$analysis_dir"
                "$GPUMDKIT_BIN" -plt "$plot_item" save > "gpumdkit_${plot_item}_${temp_value}K.log" 2>&1
            ); then
                echo "[WARN] -plt $plot_item failed in $temp_name"
            fi
            mv "$analysis_dir"/gpumdkit_${plot_item}_${temp_value}K.log "$PLOTS_ROOT/" 2>/dev/null || true

            shopt -s nullglob
            for f in "$analysis_dir"/*.png "$analysis_dir"/*.pdf "$analysis_dir"/*.svg; do
                [ -f "$f" ] || continue
                base="$(basename "$f")"
                mv -f "$f" "$PLOTS_ROOT/${temp_value}K_gpumdkit_${base}"
            done
            shopt -u nullglob
        done
    fi
done

# Arrhenius-level analysis on collected msd.out files.
if [ -z "$GPUMDKIT_ARGS" ] && [[ " $GLOBAL_PLOT_SET " == *" arrhenius_d "* || " $GLOBAL_PLOT_SET " == *" arrhenius_sigma "* ]]; then
    echo "[RUN ] Arrhenius analysis"
    ARR_TMP="$TARGET_FOLDER/arrhenius_temp"
    rm -rf "$ARR_TMP"
    mkdir -p "$ARR_TMP"

    for temp_dir in "${TEMP_DIRS[@]}"; do
        [ -d "$temp_dir" ] || continue
        temp_name="$(basename "$temp_dir")"
        temp_value="${temp_name#T}"
        temp_value="${temp_value%K}"
        out_dir="$ARR_TMP/${temp_value}K"
        mkdir -p "$out_dir"

        if [ -f "$temp_dir/msd/msd.out" ]; then
            cp "$temp_dir/msd/msd.out" "$out_dir/"
        elif [ -f "$temp_dir/msd.out" ]; then
            cp "$temp_dir/msd.out" "$out_dir/"
        fi
    done

    for plot_item in $GLOBAL_PLOT_SET; do
        if ! (
            cd "$ARR_TMP"
            "$GPUMDKIT_BIN" -plt "$plot_item" save > "gpumdkit_${plot_item}.log" 2>&1
        ); then
            echo "[WARN] global -plt $plot_item failed"
        fi
        mv "$ARR_TMP"/gpumdkit_${plot_item}.log "$PLOTS_ROOT/" 2>/dev/null || true
        collect_images "$ARR_TMP" "$PLOTS_ROOT"
    done

    rm -rf "$ARR_TMP"
fi

echo "[DONE] GPUMDkit analysis completed!"
echo "[DONE] Plots saved to: $PLOTS_ROOT"
echo "[USAGE] qsub -g tga-ishikawalab run_gpumdkit_analysis.sh [run_tag_or_abs_path]"
echo "[USAGE] RESULTS_ROOT=/abs/path qsub -g tga-ishikawalab run_gpumdkit_analysis.sh [run_tag_or_abs_path]"
