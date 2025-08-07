#!/bin/bash

# Apple Silicon Optimized LLM Fine-tuning Runner
# 애플 실리콘(M1/M2/M3) 최적화된 LLM 파인튜닝 실행 스크립트

set -e  # 오류 발생 시 스크립트 중단

echo "🍎 Apple Silicon LLM Fine-tuning Runner"
echo "======================================"

# 현재 디렉토리 확인
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "📁 Working directory: $SCRIPT_DIR"

# 아키텍처 확인
ARCH=$(uname -m)
if [[ "$ARCH" != "arm64" ]]; then
    echo "⚠️  Warning: This script is optimized for Apple Silicon (arm64)"
    echo "🖥️  Your system: $ARCH"
    read -p "🤔 Continue anyway? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "👋 Exiting. Use run_standard.sh for non-Apple Silicon systems."
        exit 1
    fi
fi

# Python 파일 존재 확인
PYTHON_FILE="fine_tuning_llms_apple_silicon_optimized.py"
if [ ! -f "$SCRIPT_DIR/$PYTHON_FILE" ]; then
    echo "❌ Error: $PYTHON_FILE not found in $SCRIPT_DIR"
    echo "📝 Please ensure the Apple Silicon optimized Python file exists."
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

# GPU 가용성 체크
echo "🔍 Checking system capabilities..."
python3 -c "
import torch
print(f'🐍 Python: {torch.__version__}')
print(f'🔥 PyTorch: {torch.__version__}')

if torch.backends.mps.is_available():
    print('✅ MPS (Metal Performance Shaders) is available!')
    print('🚀 Apple Silicon GPU acceleration ready!')
else:
    print('⚠️  MPS is not available. Using CPU.')
    
print(f'💾 Available memory: {torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else \"N/A\"} bytes')
"

# 실행 전 확인
echo "================================"
echo "🎯 Ready to start Apple Silicon optimized fine-tuning"
echo "📄 File: $PYTHON_FILE"
echo "🖥️  System: Apple Silicon ($ARCH)"
echo "🐍 Python Environment: $(python --version)"
echo "================================"

read -p "🚀 Start fine-tuning? (Y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Nn]$ ]]; then
    echo "👋 Fine-tuning cancelled."
    exit 0
fi

# 실행 시작
echo "🏁 Starting Apple Silicon optimized LLM fine-tuning..."
echo "⏰ Start time: $(date)"
echo "================================================"

# Python 스크립트 실행 (상세 로그와 함께)
python "$SCRIPT_DIR/$PYTHON_FILE" 2>&1 | tee "training_log_$(date +%Y%m%d_%H%M%S).log"

# 실행 결과 확인
EXIT_CODE=${PIPESTATUS[0]}

echo "================================================"
echo "⏰ End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
    echo "🎉 Apple Silicon fine-tuning completed successfully!"
    echo "📊 Check the training logs above for details."
    echo "💾 Model checkpoints saved in: ./results/"
    
    # 결과 디렉토리 확인
    if [ -d "$SCRIPT_DIR/results" ]; then
        echo "📁 Output files:"
        ls -la "$SCRIPT_DIR/results/"
    fi
    
    # 메모리 정리
    python3 -c "
import torch
if torch.backends.mps.is_available():
    torch.mps.empty_cache()
    print('🧹 MPS cache cleared')
"
    
else
    echo "❌ Fine-tuning failed with exit code: $EXIT_CODE"
    echo "📋 Please check the error messages above."
    echo "💡 Common solutions:"
    echo "   - Ensure sufficient memory is available"
    echo "   - Check internet connection for model downloads"
    echo "   - Verify all dependencies are installed correctly"
fi

echo "💡 Tips for next time:"
echo "   - Monitor Activity Monitor for memory usage"
echo "   - Reduce batch size if you encounter memory issues"
echo "   - Use 'top -pid \$\$' to monitor process resources"
echo
echo "👋 Thank you for using the Apple Silicon LLM Fine-tuning Runner!"

exit $EXIT_CODE