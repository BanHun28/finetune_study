#!/bin/bash

# Standard LLM Fine-tuning Runner
# 표준 LLM 파인튜닝 실행 스크립트 (NVIDIA GPU/CPU 지원)

set -e  # 오류 발생 시 스크립트 중단

echo "🖥️  Standard LLM Fine-tuning Runner"
echo "=================================="

# 현재 디렉토리 확인
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "📁 Working directory: $SCRIPT_DIR"

# 아키텍처 확인 및 안내
ARCH=$(uname -m)
echo "🖥️  System architecture: $ARCH"

if [[ "$ARCH" == "arm64" ]]; then
    echo "🍎 Apple Silicon detected!"
    echo "💡 Consider using run_apple_silicon.sh for optimized performance"
    read -p "🤔 Continue with standard version anyway? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "👋 Exiting. Use run_apple_silicon.sh for Apple Silicon optimization."
        exit 1
    fi
fi

# Python 파일 존재 확인
PYTHON_FILE="fine_tuning_llms_with_hugging_face_partial_code.py"
if [ ! -f "$SCRIPT_DIR/$PYTHON_FILE" ]; then
    echo "❌ Error: $PYTHON_FILE not found in $SCRIPT_DIR"
    echo "📝 Please ensure the standard Python file exists."
    exit 1
fi

# 가상환경 경로 설정
VENV_NAME="llm_finetuning_env"
VENV_PATH="$SCRIPT_DIR/$VENV_NAME"

# 가상환경 확인
if [ ! -d "$VENV_PATH" ]; then
    echo "❌ Virtual environment not found: $VENV_PATH"
    echo "🏗️  Please run setup_environment.sh first:"
    echo "   ./setup_environment.sh"
    exit 1
fi

# 가상환경 활성화 확인
if [[ "$VIRTUAL_ENV" != "$VENV_PATH" ]]; then
    echo "🔄 Activating virtual environment..."
    source "$VENV_PATH/bin/activate"
    echo "✅ Virtual environment activated: $(basename $VIRTUAL_ENV)"
else
    echo "✅ Virtual environment already active: $(basename $VIRTUAL_ENV)"
fi

# GPU/CPU 가용성 체크
echo "🔍 Checking system capabilities..."
python3 -c "
import torch
print(f'🐍 Python: {torch.__version__}')
print(f'🔥 PyTorch: {torch.__version__}')

# CUDA 확인
if torch.cuda.is_available():
    print('✅ CUDA is available!')
    print(f'🎮 GPU Count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'   GPU {i}: {torch.cuda.get_device_name(i)}')
        print(f'   Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print('✅ MPS (Apple Silicon) detected but running standard version')
    print('💡 Consider using run_apple_silicon.sh for better performance')
else:
    print('⚠️  No GPU acceleration available. Using CPU.')
    print('💡 Training will be slower on CPU')

# bitsandbytes 확인
try:
    import bitsandbytes
    print('✅ bitsandbytes available for quantization')
except ImportError:
    print('⚠️  bitsandbytes not available (may be expected on Apple Silicon)')
"

# 메모리 및 시스템 정보
echo "📊 System Information:"
python3 -c "
import psutil
import platform

print(f'💻 System: {platform.system()} {platform.release()}')
print(f'🖥️  CPU: {platform.processor()}')
print(f'💾 RAM: {psutil.virtual_memory().total / 1024**3:.1f} GB total, {psutil.virtual_memory().available / 1024**3:.1f} GB available')
print(f'💿 Disk: {psutil.disk_usage(\"/\").free / 1024**3:.1f} GB free')
"

# 실행 전 확인
echo "================================"
echo "🎯 Ready to start standard fine-tuning"
echo "📄 File: $PYTHON_FILE"
echo "🖥️  System: $ARCH"
echo "🐍 Python Environment: $(python --version)"
echo "================================"

read -p "🚀 Start fine-tuning? (Y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Nn]$ ]]; then
    echo "👋 Fine-tuning cancelled."
    exit 0
fi

# 실행 시작
echo "🏁 Starting standard LLM fine-tuning..."
echo "⏰ Start time: $(date)"
echo "================================================"

# 메모리 모니터링을 위한 백그라운드 프로세스 (선택적)
if command -v nvidia-smi &> /dev/null; then
    echo "🔍 GPU monitoring available (nvidia-smi)"
fi

# Python 스크립트 실행 (상세 로그와 함께)
python "$SCRIPT_DIR/$PYTHON_FILE" 2>&1 | tee "training_log_$(date +%Y%m%d_%H%M%S).log"

# 실행 결과 확인
EXIT_CODE=${PIPESTATUS[0]}

echo "================================================"
echo "⏰ End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
    echo "🎉 Standard fine-tuning completed successfully!"
    echo "📊 Check the training logs above for details."
    echo "💾 Model checkpoints saved in: ./results/"
    
    # 결과 디렉토리 확인
    if [ -d "$SCRIPT_DIR/results" ]; then
        echo "📁 Output files:"
        ls -la "$SCRIPT_DIR/results/"
    fi
    
    # CUDA 메모리 정리 (해당하는 경우)
    python3 -c "
import torch
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print('🧹 CUDA cache cleared')
"
    
else
    echo "❌ Fine-tuning failed with exit code: $EXIT_CODE"
    echo "📋 Please check the error messages above."
    echo "💡 Common solutions:"
    echo "   - Ensure CUDA drivers are properly installed (for GPU)"
    echo "   - Reduce batch size if you encounter memory issues"
    echo "   - Check internet connection for model downloads"
    echo "   - Verify all dependencies are installed correctly"
    
    if command -v nvidia-smi &> /dev/null; then
        echo "🔍 Current GPU status:"
        nvidia-smi
    fi
fi

echo "💡 Tips for next time:"
echo "   - Monitor GPU/CPU usage during training"
echo "   - Adjust batch size based on available memory"
echo "   - Use 'htop' or 'nvidia-smi' to monitor resources"
if [[ "$ARCH" == "arm64" ]]; then
    echo "   - Consider using run_apple_silicon.sh for better Apple Silicon performance"
fi
echo
echo "👋 Thank you for using the Standard LLM Fine-tuning Runner!"

exit $EXIT_CODE