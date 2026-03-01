#!/bin/bash
#$ -cwd
#$ -l cpu_8=1
#$ -l h_rt=10:00:00
#$ -N vaspkit_analysis

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${SGE_O_WORKDIR:-$SCRIPT_DIR}"
RESULTS_ROOT="${RESULTS_ROOT:-$WORK_DIR/results}"
TOOLS_DIR="$WORK_DIR/tools"
INSTALL_DIR="$TOOLS_DIR/VASPKIT"
LINK_PATH="$WORK_DIR/vaspkit"
DOWNLOAD_DIR="$TOOLS_DIR/downloads"

AIMD_ROOT="${AIMD_ROOT:-/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/01_vasp/2_aimd_tasks}"
TASK_GLOB="${TASK_GLOB:-task_*}"

RUN_SCOPE="${1:-${RUN_SCOPE:-}}"

BENCHMARK_SET="${BENCHMARK_SET:-msd rdf vacf diffusion}"
VASPKIT_TASK_MSD="${VASPKIT_TASK_MSD:-722}"
VASPKIT_TASK_RDF="${VASPKIT_TASK_RDF:-725}"
VASPKIT_TASK_VACF="${VASPKIT_TASK_VACF:-727}"
VASPKIT_TASK_DIFFUSION="${VASPKIT_TASK_DIFFUSION:-723}"

VASPKIT_BIN="${VASPKIT_BIN:-}"
VASPKIT_TARBALL="${VASPKIT_TARBALL:-}"
VASPKIT_DOWNLOAD_URL="${VASPKIT_DOWNLOAD_URL:-https://sourceforge.net/projects/vaspkit/files/Binaries/vaspkit.1.5.1.linux.x64.tar.gz/download}"

if [ ! -d "$AIMD_ROOT" ]; then
    echo "[ERROR] AIMD root not found: $AIMD_ROOT"
    exit 1
fi

if [ -n "$RUN_SCOPE" ]; then
    TASK_GLOB="$RUN_SCOPE"
fi

mkdir -p "$RESULTS_ROOT"

install_from_tarball() {
    local tarball="$1"

    rm -rf "$INSTALL_DIR"
    mkdir -p "$INSTALL_DIR"
    tar -xf "$tarball" -C "$INSTALL_DIR"

    local bin_candidate
    bin_candidate="$(find "$INSTALL_DIR" -type f -name vaspkit | head -1 || true)"
    if [ -z "$bin_candidate" ]; then
        echo "[ERROR] Cannot find vaspkit binary after extracting: $tarball"
        exit 1
    fi

    chmod +x "$bin_candidate"
    ln -sfn "$bin_candidate" "$LINK_PATH"
    VASPKIT_BIN="$bin_candidate"
}

auto_setup_vaspkit() {
    mkdir -p "$TOOLS_DIR"

    if [ -n "$VASPKIT_BIN" ] && [ -x "$VASPKIT_BIN" ]; then
        return
    fi

    if [ -x "$LINK_PATH" ]; then
        VASPKIT_BIN="$LINK_PATH"
        return
    fi

    if command -v vaspkit >/dev/null 2>&1; then
        VASPKIT_BIN="$(command -v vaspkit)"
        ln -sfn "$VASPKIT_BIN" "$LINK_PATH"
        return
    fi

    if [ -x "$INSTALL_DIR/vaspkit" ]; then
        VASPKIT_BIN="$INSTALL_DIR/vaspkit"
        ln -sfn "$VASPKIT_BIN" "$LINK_PATH"
        return
    fi

    if [ -n "$VASPKIT_TARBALL" ] && [ -f "$VASPKIT_TARBALL" ]; then
        install_from_tarball "$VASPKIT_TARBALL"
        return
    fi

    mkdir -p "$DOWNLOAD_DIR"
    ARCHIVE_PATH="$DOWNLOAD_DIR/vaspkit_latest.tar.gz"

    if command -v curl >/dev/null 2>&1; then
        if ! curl -L --fail --retry 3 -o "$ARCHIVE_PATH" "$VASPKIT_DOWNLOAD_URL"; then
            echo "[ERROR] Failed to download VASPKIT from: $VASPKIT_DOWNLOAD_URL"
            exit 1
        fi
    elif command -v wget >/dev/null 2>&1; then
        if ! wget -O "$ARCHIVE_PATH" "$VASPKIT_DOWNLOAD_URL"; then
            echo "[ERROR] Failed to download VASPKIT from: $VASPKIT_DOWNLOAD_URL"
            exit 1
        fi
    else
        echo "[ERROR] Neither curl nor wget is available for auto-download."
        exit 1
    fi

    install_from_tarball "$ARCHIVE_PATH"
}

auto_setup_vaspkit

if [ ! -x "$VASPKIT_BIN" ]; then
    echo "[ERROR] VASPKIT executable not found after auto-setup."
    exit 1
fi

echo "[INFO] AIMD root          : $AIMD_ROOT"
echo "[INFO] Work dir           : $WORK_DIR"
echo "[INFO] Script dir         : $SCRIPT_DIR"
echo "[INFO] Results root       : $RESULTS_ROOT"
echo "[INFO] VASPKIT bin        : $VASPKIT_BIN"
echo "[INFO] Benchmark set      : $BENCHMARK_SET"
echo "[INFO] Task map           : msd=$VASPKIT_TASK_MSD rdf=$VASPKIT_TASK_RDF vacf=$VASPKIT_TASK_VACF diffusion=$VASPKIT_TASK_DIFFUSION"

shopt -s nullglob
TASK_DIRS=("$AIMD_ROOT"/$TASK_GLOB)
if [ ${#TASK_DIRS[@]} -eq 0 ]; then
    echo "[ERROR] No task directories matched: $AIMD_ROOT/$TASK_GLOB"
    exit 1
fi

for task_dir in "${TASK_DIRS[@]}"; do
    [ -d "$task_dir" ] || continue
    task_name="$(basename "$task_dir")"

    if [ ! -f "$task_dir/OUTCAR" ] && [ ! -f "$task_dir/XDATCAR" ] && [ ! -f "$task_dir/vasprun.xml" ]; then
        echo "[SKIP] $(basename "$task_dir"): no VASP output found (OUTCAR/XDATCAR/vasprun.xml)"
        continue
    fi

    echo "[TASK] $task_name"
    ANALYSIS_ROOT="$RESULTS_ROOT/$task_name"
    mkdir -p "$ANALYSIS_ROOT"
    SUMMARY_FILE="$ANALYSIS_ROOT/summary.txt"
    {
        echo "Task: $task_name"
        echo "Source: $task_dir"
        echo "Results: $ANALYSIS_ROOT"
        echo "Benchmark set: $BENCHMARK_SET"
        echo "Timestamp: $(date '+%F %T')"
        echo
    } > "$SUMMARY_FILE"

    run_task() {
        local label="$1"
        local task_id="$2"
        local out_dir="$ANALYSIS_ROOT/$label"
        mkdir -p "$out_dir"

        local input_file
        for input_file in OUTCAR XDATCAR vasprun.xml CONTCAR POSCAR OSZICAR; do
            if [ -f "$task_dir/$input_file" ] && [ ! -e "$out_dir/$input_file" ]; then
                ln -s "$task_dir/$input_file" "$out_dir/$input_file"
            fi
        done

        if [ "$label" = "diffusion" ] && [ ! -e "$out_dir/MSD.dat" ] && [ -f "$ANALYSIS_ROOT/msd/MSD.dat" ]; then
            ln -s "$ANALYSIS_ROOT/msd/MSD.dat" "$out_dir/MSD.dat"
        fi

        echo "  [RUN ] $label (task $task_id)"
        echo "[RUN ] $label (task $task_id)" >> "$SUMMARY_FILE"
        if ! (
            cd "$out_dir"
            "$VASPKIT_BIN" -task "$task_id" > "$out_dir/vaspkit.log" 2>&1
        ); then
            echo "  [WARN] $label failed, see $out_dir/vaspkit.log"
            echo "[FAIL] $label log=$out_dir/vaspkit.log" >> "$SUMMARY_FILE"
            return 1
        fi
        echo "[OK  ] $label log=$out_dir/vaspkit.log" >> "$SUMMARY_FILE"
        return 0
    }

    msd_done=0

    for analysis in $BENCHMARK_SET; do
        case "$analysis" in
            msd)
                if run_task "msd" "$VASPKIT_TASK_MSD"; then
                    msd_done=1
                fi
                ;;
            rdf)
                run_task "rdf" "$VASPKIT_TASK_RDF" || true
                ;;
            vacf)
                run_task "vacf" "$VASPKIT_TASK_VACF" || true
                ;;
            diffusion)
                if [ $msd_done -eq 0 ] && [ ! -f "$ANALYSIS_ROOT/msd/MSD.dat" ]; then
                    echo "  [INFO] diffusion needs MSD.dat; running msd first"
                    echo "[INFO] diffusion needs MSD.dat; running msd first" >> "$SUMMARY_FILE"
                    if run_task "msd" "$VASPKIT_TASK_MSD"; then
                        msd_done=1
                    fi
                fi
                run_task "diffusion" "$VASPKIT_TASK_DIFFUSION" || true
                ;;
            *)
                echo "  [SKIP] Unknown analysis key: $analysis"
                echo "[SKIP] Unknown analysis key: $analysis" >> "$SUMMARY_FILE"
                ;;
        esac
    done

    echo >> "$SUMMARY_FILE"
    echo "Finished: $(date '+%F %T')" >> "$SUMMARY_FILE"
done

echo "[DONE] VASPKIT benchmark analysis completed."
echo "[DONE] Results saved under: $RESULTS_ROOT"
