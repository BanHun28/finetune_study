#!/bin/bash

# LLM Fine-tuning Master Runner
# 시스템을 자동 감지하여 최적의 실행 방법을 선택하는 통합 스크립트

set -e  # 오류 발생 시 스크립트 중단

echo "🤖 LLM Fine-tuning Master Runner"
echo "==============================="
echo "🎯 Automatically detecting your system and choosing the best execution method"
echo

# 현재 디렉토리 확인
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "📁 Working directory: $SCRIPT_DIR"

# 시스템 정보 수집
ARCH=$(uname -m)
OS=$(uname -s)

echo "🔍 System Detection:"
echo "   OS: $OS"
echo "   Architecture: $ARCH"

# 필요한 파일들 존재 확인
echo "📋 Checking required files..."

REQUIRED_FILES=(
    "setup_environment.sh"
    "run_apple_silicon.sh"  
    "run_standard.sh"
    "requirements.txt"
    "fine_tuning_llms_with_hugging_face_partial_code.py"
    "fine_tuning_llms_apple_silicon_optimized.py"
)

MISSING_FILES=()
for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$SCRIPT_DIR/$file" ]; then
        MISSING_FILES+=("$file")
    fi
done

if [ ${#MISSING_FILES[@]} -ne 0 ]; then
    echo "❌ Missing required files:"
    for file in "${MISSING_FILES[@]}"; do
        echo "   - $file"
    done
    echo "💡 Please ensure all files are present in the directory."
    exit 1
fi

echo "✅ All required files found!"

# 가상환경 확인
VENV_NAME="llm_finetuning_env"
VENV_PATH="$SCRIPT_DIR/$VENV_NAME"

if [ ! -d "$VENV_PATH" ]; then
    echo "⚠️  Virtual environment not found!"
    echo "🏗️  Setting up environment first..."
    
    read -p "🤔 Run environment setup now? (Y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Nn]$ ]]; then
        echo "👋 Please run './setup_environment.sh' first."
        exit 1
    fi
    
    echo "🚀 Running environment setup..."
    "$SCRIPT_DIR/setup_environment.sh"
fi

# Python 및 PyTorch 가용성 체크
echo "🔍 Checking Python and PyTorch capabilities..."

# 가상환경 활성화
source "$VENV_PATH/bin/activate"

# 시스템 성능 체크
SYSTEM_INFO=$(python3 -c "
import sys
import torch
import platform

print('PYTHON_VERSION=' + sys.version.split()[0])
print('PYTORCH_VERSION=' + torch.__version__)
print('PLATFORM=' + platform.platform())

# GPU 가용성 체크
gpu_available = False
gpu_type = 'none'

if torch.cuda.is_available():
    gpu_available = True
    gpu_type = 'cuda'
    print('CUDA_AVAILABLE=true')
    print('CUDA_DEVICES=' + str(torch.cuda.device_count()))
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    gpu_available = True  
    gpu_type = 'mps'
    print('MPS_AVAILABLE=true')
else:
    print('GPU_AVAILABLE=false')

print('GPU_TYPE=' + gpu_type)
print('RECOMMENDED=' + ('apple_silicon' if gpu_type == 'mps' else 'standard'))
")

# 환경 변수로 결과 저장
eval "$SYSTEM_INFO"

echo "📊 System Analysis:"
echo "   Python: $PYTHON_VERSION"
echo "   PyTorch: $PYTORCH_VERSION"
echo "   GPU Type: $GPU_TYPE"

# 실행 방법 결정 및 안내
echo "================================"
echo "🎯 Execution Recommendation"
echo "================================"

if [ "$ARCH" = "arm64" ] && [ "$GPU_TYPE" = "mps" ]; then
    echo "🍎 Apple Silicon with MPS detected!"
    echo "✨ Recommended: Apple Silicon optimized version"
    echo "   - Uses Metal Performance Shaders (MPS)"
    echo "   - Optimized for bfloat16 precision"  
    echo "   - Memory efficient for unified memory"
    
    DEFAULT_CHOICE="apple"
    RECOMMENDED_SCRIPT="run_apple_silicon.sh"
    
elif [ "$GPU_TYPE" = "cuda" ]; then
    echo "🎮 NVIDIA CUDA GPU detected!"
    echo "✨ Recommended: Standard version with GPU acceleration"
    echo "   - CUDA devices: $CUDA_DEVICES"
    echo "   - Supports bitsandbytes quantization"
    echo "   - Optimized for NVIDIA GPUs"
    
    DEFAULT_CHOICE="standard"
    RECOMMENDED_SCRIPT="run_standard.sh"
    
else
    echo "🖥️  CPU-only system detected"
    echo "✨ Recommended: Standard version (CPU mode)"
    echo "   - Will use CPU for training (slower but works)"
    echo "   - Consider using a system with GPU for better performance"
    
    DEFAULT_CHOICE="standard"  
    RECOMMENDED_SCRIPT="run_standard.sh"
fi

echo
echo "Available options:"
echo "1️⃣  Apple Silicon optimized (recommended for M1/M2/M3 Macs)"
echo "2️⃣  Standard version (recommended for NVIDIA GPUs and other systems)"
echo "3️⃣  Let me choose manually"
echo "4️⃣  Exit"

# 사용자 선택
echo
if [ "$DEFAULT_CHOICE" = "apple" ]; then
    read -p "🤔 Choose option (1/2/3/4) [default: 1]: " -n 1 -r
    echo
    REPLY=${REPLY:-1}
else
    read -p "🤔 Choose option (1/2/3/4) [default: 2]: " -n 1 -r  
    echo
    REPLY=${REPLY:-2}
fi

case $REPLY in
    1)
        echo "🍎 Running Apple Silicon optimized version..."
        exec "$SCRIPT_DIR/run_apple_silicon.sh"
        ;;
    2)
        echo "🖥️  Running standard version..."
        exec "$SCRIPT_DIR/run_standard.sh"
        ;;
    3)
        echo "🔧 Manual selection:"
        echo "   Apple Silicon: ./run_apple_silicon.sh"
        echo "   Standard:      ./run_standard.sh"
        echo "   Setup:         ./setup_environment.sh"
        echo
        echo "👋 Exiting for manual execution."
        ;;
    4|q|Q)
        echo "👋 Exiting."
        ;;
    *)
        echo "❌ Invalid option. Exiting."
        exit 1
        ;;
esac

echo "🎉 Thank you for using the LLM Fine-tuning Master Runner!"