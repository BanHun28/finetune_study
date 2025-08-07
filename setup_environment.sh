#!/bin/bash

# LLM Fine-tuning Environment Setup Script
# 가상환경 생성, 활성화 및 패키지 설치 자동화 스크립트

set -e  # 오류 발생 시 스크립트 중단

echo "🚀 LLM Fine-tuning Environment Setup Starting..."
echo "================================================"

# 현재 디렉토리 확인
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "📁 Working directory: $SCRIPT_DIR"

# Python 버전 확인
echo "🐍 Checking Python version..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "✅ Python $PYTHON_VERSION detected"

# 가상환경 이름 설정
VENV_NAME="llm_finetuning_env"
VENV_PATH="$SCRIPT_DIR/$VENV_NAME"

# 기존 가상환경 확인 및 삭제 옵션
if [ -d "$VENV_PATH" ]; then
    echo "⚠️  Virtual environment '$VENV_NAME' already exists."
    read -p "🤔 Do you want to remove it and create a new one? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "🗑️  Removing existing virtual environment..."
        rm -rf "$VENV_PATH"
    else
        echo "📦 Using existing virtual environment..."
    fi
fi

# 가상환경 생성
if [ ! -d "$VENV_PATH" ]; then
    echo "🏗️  Creating virtual environment '$VENV_NAME'..."
    python3 -m venv "$VENV_PATH"
    echo "✅ Virtual environment created successfully!"
fi

# 가상환경 활성화
echo "🔄 Activating virtual environment..."
source "$VENV_PATH/bin/activate"

# pip 업그레이드
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# 시스템 아키텍처 감지
ARCH=$(uname -m)
echo "🖥️  System architecture: $ARCH"

# Apple Silicon 여부 확인
if [[ "$ARCH" == "arm64" ]]; then
    echo "🍎 Apple Silicon detected - optimized installation"
    IS_APPLE_SILICON=true
else
    echo "🖥️  Intel/AMD x86_64 detected - standard installation"
    IS_APPLE_SILICON=false
fi

# PyTorch 설치 (Apple Silicon 최적화)
if $IS_APPLE_SILICON; then
    echo "📦 Installing PyTorch with Apple Silicon optimization..."
    pip install torch torchvision torchaudio
else
    echo "📦 Installing PyTorch (standard)..."
    pip install torch torchvision torchaudio
fi

# requirements.txt가 있는지 확인
if [ -f "$SCRIPT_DIR/requirements.txt" ]; then
    # Apple Silicon의 경우 bitsandbytes 제외
    if $IS_APPLE_SILICON; then
        echo "📋 Installing requirements (excluding bitsandbytes for Apple Silicon)..."
        grep -v "bitsandbytes" "$SCRIPT_DIR/requirements.txt" > temp_requirements.txt
        pip install -r temp_requirements.txt
        rm temp_requirements.txt
    else
        echo "📋 Installing requirements..."
        pip install -r "$SCRIPT_DIR/requirements.txt"
    fi
else
    echo "⚠️  requirements.txt not found. Installing core packages manually..."
    pip install transformers datasets peft trl accelerate huggingface-hub
    if ! $IS_APPLE_SILICON; then
        pip install bitsandbytes
    fi
fi

# Jupyter Notebook 지원
echo "📓 Setting up Jupyter kernel..."
pip install ipykernel
python -m ipykernel install --user --name="$VENV_NAME" --display-name="LLM Fine-tuning ($VENV_NAME)"

# 설치 완료 메시지
echo "================================================"
echo "✅ Environment setup completed successfully!"
echo "================================================"
echo
echo "📝 Next steps:"
echo "1. Activate the virtual environment:"
echo "   source $VENV_PATH/bin/activate"
echo
if $IS_APPLE_SILICON; then
    echo "2. Run the Apple Silicon optimized version:"
    echo "   python fine_tuning_llms_apple_silicon_optimized.py"
else
    echo "2. Run the standard version:"
    echo "   python fine_tuning_llms_with_hugging_face_partial_code.py"
fi
echo
echo "3. Or use the automated run scripts:"
echo "   ./run_apple_silicon.sh (for Apple Silicon)"
echo "   ./run_standard.sh (for other systems)"
echo
echo "4. To deactivate the virtual environment:"
echo "   deactivate"
echo

# 활성화 스크립트 생성
cat > "$SCRIPT_DIR/activate_env.sh" << EOF
#!/bin/bash
# Quick activation script for the LLM fine-tuning environment
source "$VENV_PATH/bin/activate"
echo "🌟 LLM Fine-tuning environment activated!"
echo "🐍 Python: \$(which python)"
echo "📦 Pip: \$(which pip)"
EOF

chmod +x "$SCRIPT_DIR/activate_env.sh"

echo "💡 Quick activation script created: ./activate_env.sh"
echo "🎉 Setup complete! Happy fine-tuning!"