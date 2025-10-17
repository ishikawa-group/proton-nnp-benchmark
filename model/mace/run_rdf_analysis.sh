#!/bin/bash

# Run MACE RDF analysis

# Default parameters
TEMPERATURE=700
TRAJECTORY="mace_md_results/trajectory_700K.xyz"
OUTPUT_DIR="result/mace/rdf"
RMAX=10.0
NBINS=200
PAIRS="O-O O-H H-H"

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
        --rmax)
            RMAX="$2"
            shift 2
            ;;
        --nbins)
            NBINS="$2"
            shift 2
            ;;
        --pairs)
            PAIRS="$2"
            shift 2
            ;;
        --oh-only)
            OH_ONLY=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  -t, --temperature <K>   Temperature in Kelvin (default: 700)"
            echo "  -f, --file <path>      Path to trajectory file"
            echo "  -o, --output <dir>     Output directory"
            echo "  --rmax <Å>             Maximum radius (default: 10.0)"
            echo "  --nbins <n>            Number of bins (default: 200)"
            echo "  --pairs <pairs>        Space-separated pairs (default: 'O-O O-H H-H')"
            echo "  --oh-only              Only run O-H analysis"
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
LOG_FILE="${OUTPUT_DIR}/rdf_analysis.log"

echo "MACE RDF Analysis" | tee "$LOG_FILE"
echo "=================" | tee -a "$LOG_FILE"
echo "Temperature: $TEMPERATURE K" | tee -a "$LOG_FILE"
echo "Trajectory: $TRAJECTORY" | tee -a "$LOG_FILE"
echo "Output directory: $OUTPUT_DIR" | tee -a "$LOG_FILE"
echo "Max radius: $RMAX Å" | tee -a "$LOG_FILE"
echo "Number of bins: $NBINS" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Run standard RDF analysis if not OH-only
if [ -z "$OH_ONLY" ]; then
    echo "Running RDF analysis for pairs: $PAIRS" | tee -a "$LOG_FILE"
    python model/mace/analyze_rdf.py \
        "$TRAJECTORY" \
        --temperature "$TEMPERATURE" \
        --output-dir "$OUTPUT_DIR/rdf" \
        --rmax "$RMAX" \
        --nbins "$NBINS" \
        --pairs $PAIRS \
        2>&1 | tee -a "$LOG_FILE"
    
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        echo "RDF analysis failed!" | tee -a "$LOG_FILE"
        exit 1
    fi
fi

# Always run O-H specific analysis
echo "" | tee -a "$LOG_FILE"
echo "Running O-H specific analysis..." | tee -a "$LOG_FILE"
python model/mace/analyze_oh_rdf.py \
    "$TRAJECTORY" \
    --temperature "$TEMPERATURE" \
    --output-dir "$OUTPUT_DIR/oh_rdf" \
    --rmax 3.0 \
    --nbins 300 \
    --analyze-bonding \
    2>&1 | tee -a "$LOG_FILE"

if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "Analysis completed successfully!" | tee -a "$LOG_FILE"
    echo "Results saved in: $OUTPUT_DIR" | tee -a "$LOG_FILE"
    
    # List output files
    echo "" | tee -a "$LOG_FILE"
    echo "Output files:" | tee -a "$LOG_FILE"
    find "$OUTPUT_DIR" -type f -name "*.png" -o -name "*.dat" -o -name "*.txt" | sort | tee -a "$LOG_FILE"
else
    echo "" | tee -a "$LOG_FILE"
    echo "O-H analysis failed!" | tee -a "$LOG_FILE"
    exit 1
fi
