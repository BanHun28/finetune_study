#!/bin/bash

# Fine-tuned Model Testing Script
# 파인튜닝된 모델을 테스트하는 스크립트

set -e  # 오류 발생 시 스크립트 중단

echo "🧪 Fine-tuned Model Testing Script"
echo "=================================="

# 현재 디렉토리 확인
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "📁 Working directory: $SCRIPT_DIR"

# 가상환경 확인 및 활성화
VENV_NAME="llm_finetuning_env"
VENV_PATH="$SCRIPT_DIR/$VENV_NAME"

if [ ! -d "$VENV_PATH" ]; then
    echo "❌ Virtual environment not found at $VENV_PATH"
    echo "💡 Please run './setup_environment.sh' first."
    exit 1
fi

echo "🔄 Activating virtual environment..."
source "$VENV_PATH/bin/activate"

# Python 버전 및 PyTorch 확인
echo "📊 System Information:"
python3 -c "
import sys
import torch
print(f'Python: {sys.version.split()[0]}')
print(f'PyTorch: {torch.__version__}')

if torch.cuda.is_available():
    print(f'CUDA: Available ({torch.cuda.device_count()} devices)')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print('MPS: Available (Apple Silicon)')
else:
    print('Device: CPU only')
"

# 사용 가능한 체크포인트 확인
echo
echo "🔍 Available checkpoints:"
RESULTS_DIR="$SCRIPT_DIR/results"
CHECKPOINTS=()

if [ -d "$RESULTS_DIR" ]; then
    for dir in "$RESULTS_DIR"/checkpoint-*; do
        if [ -d "$dir" ]; then
            checkpoint_name=$(basename "$dir")
            echo "   📦 $checkpoint_name"
            CHECKPOINTS+=("$dir")
        fi
    done
else
    echo "❌ Results directory not found: $RESULTS_DIR"
    echo "💡 Please run the fine-tuning script first."
    exit 1
fi

if [ ${#CHECKPOINTS[@]} -eq 0 ]; then
    echo "❌ No checkpoints found in $RESULTS_DIR"
    echo "💡 Please run the fine-tuning script first."
    exit 1
fi

# 최신 체크포인트 선택 (가장 높은 번호)
LATEST_CHECKPOINT=""
LATEST_NUM=0

for checkpoint in "${CHECKPOINTS[@]}"; do
    num=$(basename "$checkpoint" | grep -o '[0-9]*')
    if [ "$num" -gt "$LATEST_NUM" ]; then
        LATEST_NUM=$num
        LATEST_CHECKPOINT="$checkpoint"
    fi
done

echo
echo "🎯 Latest checkpoint: $(basename "$LATEST_CHECKPOINT")"

# 테스트 옵션 선택
echo
echo "Testing options:"
echo "1️⃣  Interactive mode (chat with the model)"
echo "2️⃣  Batch test (test with predefined prompts)"
echo "3️⃣  Custom checkpoint path"
echo "4️⃣  Exit"

echo
read -p "🤔 Choose option (1/2/3/4) [default: 1]: " -n 1 -r
echo
REPLY=${REPLY:-1}

case $REPLY in
    1)
        echo "🗣️  Starting interactive mode..."
        echo "   Checkpoint: $LATEST_CHECKPOINT"
        echo
        python3 "$SCRIPT_DIR/test_model_interactive.py" --checkpoint "$LATEST_CHECKPOINT"
        ;;
    2)
        echo "🧪 Starting batch test..."
        echo "   Checkpoint: $LATEST_CHECKPOINT"
        echo
        python3 "$SCRIPT_DIR/test_model_interactive.py" --checkpoint "$LATEST_CHECKPOINT" --batch-test
        ;;
    3)
        echo "📝 Enter custom checkpoint path:"
        read -p "Path: " custom_path
        
        if [ ! -d "$custom_path" ]; then
            echo "❌ Checkpoint not found: $custom_path"
            exit 1
        fi
        
        echo "🎯 Testing mode:"
        echo "1️⃣  Interactive"
        echo "2️⃣  Batch test"
        read -p "Choose (1/2): " -n 1 -r
        echo
        
        if [ "$REPLY" = "1" ]; then
            python3 "$SCRIPT_DIR/test_model_interactive.py" --checkpoint "$custom_path"
        elif [ "$REPLY" = "2" ]; then
            python3 "$SCRIPT_DIR/test_model_interactive.py" --checkpoint "$custom_path" --batch-test
        else
            echo "❌ Invalid option"
            exit 1
        fi
        ;;
    4|q|Q)
        echo "👋 Exiting."
        ;;
    *)
        echo "❌ Invalid option. Exiting."
        exit 1
        ;;
esac

echo
echo "🎉 Testing completed!"