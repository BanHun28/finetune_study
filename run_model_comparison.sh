#!/bin/bash

# Model Comparison Script
# 원본 모델과 파인튜닝된 모델을 비교하는 스크립트

set -e  # 오류 발생 시 스크립트 중단

echo "🔍 Model Comparison Script"
echo "========================="
echo "Compare original vs fine-tuned model responses"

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
echo "🎯 Using checkpoint: $(basename "$LATEST_CHECKPOINT")"

# 비교 옵션 선택
echo
echo "Comparison options:"
echo "1️⃣  Quick comparison (predefined prompts)"
echo "2️⃣  Interactive comparison (enter your own prompts)"  
echo "3️⃣  Detailed analysis (multiple test cases)"
echo "4️⃣  Custom checkpoint comparison"
echo "5️⃣  Exit"

echo
read -p "🤔 Choose option (1/2/3/4/5) [default: 1]: " -n 1 -r
echo
REPLY=${REPLY:-1}

case $REPLY in
    1)
        echo "🚀 Running quick comparison..."
        python3 "$SCRIPT_DIR/compare_models.py" --mode quick --checkpoint "$LATEST_CHECKPOINT"
        ;;
    2)
        echo "💬 Starting interactive comparison..."
        python3 "$SCRIPT_DIR/compare_models.py" --mode interactive --checkpoint "$LATEST_CHECKPOINT"
        ;;
    3)
        echo "📊 Running detailed analysis..."
        python3 "$SCRIPT_DIR/compare_models.py" --mode detailed --checkpoint "$LATEST_CHECKPOINT"
        ;;
    4)
        echo "📝 Available checkpoints:"
        for i in "${!CHECKPOINTS[@]}"; do
            checkpoint="${CHECKPOINTS[i]}"
            echo "   $((i+1)). $(basename "$checkpoint")"
        done
        
        echo
        read -p "Choose checkpoint number: " checkpoint_choice
        
        if [[ "$checkpoint_choice" =~ ^[0-9]+$ ]] && [ "$checkpoint_choice" -ge 1 ] && [ "$checkpoint_choice" -le ${#CHECKPOINTS[@]} ]; then
            selected_checkpoint=${CHECKPOINTS[$((checkpoint_choice-1))]}
            echo "🎯 Selected: $(basename "$selected_checkpoint")"
            
            echo "Comparison mode:"
            echo "1️⃣  Quick"
            echo "2️⃣  Interactive"
            echo "3️⃣  Detailed"
            
            read -p "Choose mode (1/2/3): " -n 1 -r
            echo
            
            case $REPLY in
                1)
                    python3 "$SCRIPT_DIR/compare_models.py" --mode quick --checkpoint "$selected_checkpoint"
                    ;;
                2)
                    python3 "$SCRIPT_DIR/compare_models.py" --mode interactive --checkpoint "$selected_checkpoint"
                    ;;
                3)
                    python3 "$SCRIPT_DIR/compare_models.py" --mode detailed --checkpoint "$selected_checkpoint"
                    ;;
                *)
                    echo "❌ Invalid mode"
                    exit 1
                    ;;
            esac
        else
            echo "❌ Invalid checkpoint selection"
            exit 1
        fi
        ;;
    5|q|Q)
        echo "👋 Exiting."
        ;;
    *)
        echo "❌ Invalid option. Exiting."
        exit 1
        ;;
esac

echo
echo "🎉 Model comparison completed!"