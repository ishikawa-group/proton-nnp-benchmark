#!/bin/bash

# Run MACE microscopic transport analysis with PBC

# Default parameters
TEMPERATURE=700
TIMESTEP=0.5
SAVE_INTERVAL=10
TRAJECTORY="mace_md_results/trajectory_700K.xyz"
OUTPUT_DIR="result/mace/microscopic_analysis_pbc"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -t|--temperature)
            TEMPERATURE="$2"
            shift 2
            ;;
        -f|--file)
            TRAJECTORY="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -ts|--timestep)
            TIMESTEP="$2"
            shift 2
            ;;
        -si|--save-interval)
            SAVE_INTERVAL="$2"
            shift 2
            ;;
        --smooth)
            SMOOTH_FLAG="--smooth-trajectory"
            shift
            ;;
        --network)
            NETWORK_FLAG="--analyze-network"
            shift
            ;;
        --concerted)
            CONCERTED_FLAG="--detect-concerted"
            shift
            ;;
        --verbose)
            VERBOSE_FLAG="--verbose"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  -t, --temperature <K>      Temperature in Kelvin (default: 700)"
            echo "  -f, --file <path>         Path to trajectory file"
            echo "  -o, --output <dir>        Output directory"
            echo "  -ts, --timestep <fs>      MD timestep in fs (default: 0.5)"
            echo "  -si, --save-interval <n>  Save interval (default: 10)"
            echo "  --smooth                  Apply trajectory smoothing"
            echo "  --network                 Analyze percolation network"
            echo "  --concerted               Detect concerted hopping"
            echo "  --verbose                 Verbose output"
            exit 1
            ;;
    esac
done

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Add timestamp to output directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="${OUTPUT_DIR}_${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR"

# Log file
LOG_FILE="${OUTPUT_DIR}/microscopic_analysis_pbc.log"

echo "MACE Microscopic Transport Analysis with PBC" | tee "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE"
echo "Temperature: $TEMPERATURE K" | tee -a "$LOG_FILE"
echo "Trajectory: $TRAJECTORY" | tee -a "$LOG_FILE"
echo "Output directory: $OUTPUT_DIR" | tee -a "$LOG_FILE"
echo "Timestep: $TIMESTEP fs" | tee -a "$LOG_FILE"
echo "Save interval: $SAVE_INTERVAL" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Run analysis
python model/mace/microscopic_transport_analysis_pbc.py \
    "$TRAJECTORY" \
    --temperature "$TEMPERATURE" \
    --timestep "$TIMESTEP" \
    --save-interval "$SAVE_INTERVAL" \
    --output-dir "$OUTPUT_DIR" \
    --save-hop-trajectory \
    $SMOOTH_FLAG \
    $NETWORK_FLAG \
    $CONCERTED_FLAG \
    $VERBOSE_FLAG \
    2>&1 | tee -a "$LOG_FILE"

# Check if analysis completed successfully
if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "Analysis completed successfully!" | tee -a "$LOG_FILE"
    echo "Results saved in: $OUTPUT_DIR" | tee -a "$LOG_FILE"
    
    # List output files
    echo "" | tee -a "$LOG_FILE"
    echo "Output files:" | tee -a "$LOG_FILE"
    ls -la "$OUTPUT_DIR" | tee -a "$LOG_FILE"
else
    echo "" | tee -a "$LOG_FILE"
    echo "Analysis failed!" | tee -a "$LOG_FILE"
    exit 1
fi
