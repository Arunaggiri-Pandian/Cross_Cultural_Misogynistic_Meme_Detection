#!/bin/bash
# ============================================================================
# Run script for Cross-Cultural Misogynistic Meme Detection
# CC-MMD Grand Challenge @ ICMI 2026
# Team: CHMOD_777
# ============================================================================

# ----------------------------------------------------------------------------
# Project paths (must be set first for SSL config)
# ----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"
SRC_DIR="$PROJECT_DIR/src"
DATA_DIR="$PROJECT_DIR/data"
CONFIG_DIR="$PROJECT_DIR/configs"
OUTPUT_DIR="$PROJECT_DIR/outputs"

# Reduce HuggingFace verbosity
export TRANSFORMERS_VERBOSITY=warning
export HF_HUB_DISABLE_TELEMETRY=1

# ----------------------------------------------------------------------------
# HuggingFace Token (for gated models like PaliGemma)
# Loaded from .env file — do NOT hardcode tokens in scripts
# ----------------------------------------------------------------------------
if [ -f "$PROJECT_DIR/.env" ]; then
    set -a
    source "$PROJECT_DIR/.env"
    set +a
fi

if [ -z "$HF_TOKEN" ]; then
    echo "WARNING: HF_TOKEN not set. Create a .env file with HF_TOKEN=your_token"
    echo "Some gated models (PaliGemma, etc.) may not be accessible."
fi

# Activate virtual environment if it exists
if [ -d "$PROJECT_DIR/.venv" ]; then
    source "$PROJECT_DIR/.venv/bin/activate"
    echo "Virtual environment activated"
fi

# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------

function show_help() {
    echo "Usage: ./run.sh <command> [options]"
    echo ""
    echo "Commands:"
    echo "  setup                Set up the virtual environment"
    echo "  analyze-data         Analyze dataset distributions"
    echo "  train-multimodal     Train CLIP / separate-encoder model"
    echo "  train-vlm            Train VLM with LoRA (Qwen2-VL, InternVL, etc.)"
    echo "  predict              Generate predictions on test data"
    echo "  batch-predict        Generate multi-run predictions for submission"
    echo "  analyze-model        Analyze model performance with confusion matrix"
    echo ""
    echo "Examples:"
    echo "  ./run.sh setup"
    echo "  ./run.sh analyze-data"
    echo "  ./run.sh train-multimodal --config configs/clip_base.json"
    echo "  ./run.sh train-vlm --config configs/qwen2_vl_7b.json"
    echo "  ./run.sh predict --model outputs/models/clip_base --task B"
    echo "  ./run.sh batch-predict --task B --team CHMOD_777"
    echo "  ./run.sh analyze-model --model outputs/models/clip_base"
}

function setup_env() {
    echo "Setting up virtual environment with uv..."
    cd "$PROJECT_DIR"

    # Create venv with Python 3.11
    uv venv --python 3.11 .venv

    # Activate
    source .venv/bin/activate

    # Install dependencies (use --native-tls for corporate network)
    uv pip install -r requirements.txt --native-tls

    echo ""
    echo "Setup complete! Activate with: source .venv/bin/activate"
}

function analyze_data() {
    echo "Analyzing dataset distributions..."
    python "$SRC_DIR/data_utils.py" --data_dir "$DATA_DIR"
}

function train_multimodal() {
    # Default values
    CONFIG="$CONFIG_DIR/clip_base.json"
    GPU=0

    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --config)
                CONFIG="$2"
                shift 2
                ;;
            --gpu)
                GPU="$2"
                shift 2
                ;;
            *)
                echo "Unknown option: $1"
                exit 1
                ;;
        esac
    done

    echo "Training multimodal model..."
    echo "  Config: $CONFIG"
    echo "  GPU: $GPU"
    echo ""

    CUDA_VISIBLE_DEVICES=$GPU python "$SRC_DIR/train_multimodal.py" \
        --config "$CONFIG" \
        --data_dir "$DATA_DIR"
}

function train_vlm() {
    # Default values
    CONFIG="$CONFIG_DIR/qwen2_vl_7b.json"
    GPU=0

    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --config)
                CONFIG="$2"
                shift 2
                ;;
            --gpu)
                GPU="$2"
                shift 2
                ;;
            *)
                echo "Unknown option: $1"
                exit 1
                ;;
        esac
    done

    echo "Training VLM with LoRA..."
    echo "  Config: $CONFIG"
    echo "  GPU: $GPU"
    echo ""

    CUDA_VISIBLE_DEVICES=$GPU python "$SRC_DIR/train_vlm.py" \
        --config "$CONFIG" \
        --data_dir "$DATA_DIR"
}

function predict() {
    # Default values
    MODEL_DIR=""
    TEST_DIR="$DATA_DIR"
    PRED_OUTPUT="$OUTPUT_DIR/predictions"
    TASK="B"

    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --model)
                MODEL_DIR="$2"
                shift 2
                ;;
            --test)
                TEST_DIR="$2"
                shift 2
                ;;
            --output)
                PRED_OUTPUT="$2"
                shift 2
                ;;
            --task)
                TASK="$2"
                shift 2
                ;;
            *)
                echo "Unknown option: $1"
                exit 1
                ;;
        esac
    done

    if [ -z "$MODEL_DIR" ]; then
        echo "Error: --model is required"
        exit 1
    fi

    echo "Generating predictions..."
    echo "  Model: $MODEL_DIR"
    echo "  Test dir: $TEST_DIR"
    echo "  Task: $TASK"
    echo "  Output: $PRED_OUTPUT"
    echo ""

    python "$SRC_DIR/inference.py" \
        --model "$MODEL_DIR" \
        --test_dir "$TEST_DIR" \
        --output "$PRED_OUTPUT" \
        --task "$TASK"
}

function batch_predict() {
    # Default values
    TEST_DIR="$DATA_DIR"
    PRED_OUTPUT="$OUTPUT_DIR/predictions"
    TEAM_NAME="CHMOD_777"
    TASK="B"

    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --test)
                TEST_DIR="$2"
                shift 2
                ;;
            --output)
                PRED_OUTPUT="$2"
                shift 2
                ;;
            --team)
                TEAM_NAME="$2"
                shift 2
                ;;
            --task)
                TASK="$2"
                shift 2
                ;;
            *)
                echo "Unknown option: $1"
                exit 1
                ;;
        esac
    done

    echo "Running batch inference for multi-run submission..."
    echo "  Test dir: $TEST_DIR"
    echo "  Task: $TASK"
    echo "  Output: $PRED_OUTPUT"
    echo "  Team: $TEAM_NAME"
    echo ""

    python "$SRC_DIR/batch_inference.py" \
        --test_dir "$TEST_DIR" \
        --output "$PRED_OUTPUT" \
        --team "$TEAM_NAME" \
        --task "$TASK"
}

function analyze_model() {
    # Default values
    MODEL_DIR=""
    SPLIT="dev"
    ANALYSIS_OUTPUT="$OUTPUT_DIR"

    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --model)
                MODEL_DIR="$2"
                shift 2
                ;;
            --split)
                SPLIT="$2"
                shift 2
                ;;
            --output)
                ANALYSIS_OUTPUT="$2"
                shift 2
                ;;
            *)
                echo "Unknown option: $1"
                exit 1
                ;;
        esac
    done

    if [ -z "$MODEL_DIR" ]; then
        echo "Error: --model is required"
        exit 1
    fi

    echo "Analyzing model..."
    echo "  Model: $MODEL_DIR"
    echo "  Split: $SPLIT"
    echo ""

    python "$SRC_DIR/analyze.py" \
        --model "$MODEL_DIR" \
        --data_dir "$DATA_DIR" \
        --output "$ANALYSIS_OUTPUT" \
        --split "$SPLIT"
}

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
case "${1:-}" in
    setup)
        setup_env
        ;;
    analyze-data)
        analyze_data
        ;;
    train-multimodal)
        shift
        train_multimodal "$@"
        ;;
    train-vlm)
        shift
        train_vlm "$@"
        ;;
    predict)
        shift
        predict "$@"
        ;;
    batch-predict)
        shift
        batch_predict "$@"
        ;;
    analyze-model)
        shift
        analyze_model "$@"
        ;;
    help|--help|-h|"")
        show_help
        ;;
    *)
        echo "Unknown command: $1"
        show_help
        exit 1
        ;;
esac
