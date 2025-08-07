# 🤖 LLM Fine-tuning with Hugging Face

Hugging Face 생태계를 활용한 대규모 언어모델(LLM) 파인튜닝 프로젝트입니다. 애플 실리콘과 NVIDIA GPU 모두를 지원하며, 자동화된 스크립트로 쉽게 실행할 수 있습니다.

## 📋 목차

- [✨ 주요 특징](#-주요-특징)
- [🛠️ 요구사항](#️-요구사항)
- [🚀 빠른 시작](#-빠른-시작)
- [📁 파일 구조](#-파일-구조)
- [🎯 실행 방법](#-실행-방법)
- [🔧 고급 설정](#-고급-설정)
- [❓ 문제 해결](#-문제-해결)
- [🤝 기여하기](#-기여하기)

## ✨ 주요 특징

### 🍎 애플 실리콘 최적화
- **MPS(Metal Performance Shaders)** 백엔드 지원
- **bfloat16** 데이터 타입으로 메모리 효율성 극대화
- 통합 메모리 아키텍처 활용
- M1/M2/M3 칩에서 GPU 가속 지원

### 🎮 NVIDIA GPU 지원  
- **CUDA** 가속 지원
- **bitsandbytes** 양자화로 메모리 절약
- 다중 GPU 환경 지원
- 4bit/8bit 양자화 옵션

### 🧠 효율적 파인튜닝
- **LoRA(Low-Rank Adaptation)** 를 통한 파라미터 효율적 학습
- **PEFT(Parameter Efficient Fine-Tuning)** 프레임워크
- **SFT(Supervised Fine-Tuning)** 방식 지원
- 의료 도메인 특화 데이터셋 활용

### 🔄 자동화된 실행
- 시스템 자동 감지 및 최적화
- 원클릭 환경 설정
- 상세한 로깅 및 모니터링
- 에러 처리 및 복구 지원

## 🛠️ 요구사항

### 시스템 요구사항
- **Python 3.8+**
- **8GB+ RAM** (권장: 16GB+)
- **10GB+ 디스크 공간**
- **인터넷 연결** (모델 다운로드용)

### 하드웨어 지원
| 하드웨어 | 지원 상태 | 최적화 |
|---------|---------|--------|
| 🍎 Apple Silicon (M1/M2/M3) | ✅ 완전 지원 | MPS 백엔드 |
| 🎮 NVIDIA GPU | ✅ 완전 지원 | CUDA + bitsandbytes |
| 🖥️ CPU Only | ✅ 지원 | 느리지만 동작 |
| 🔥 AMD GPU | ⚠️ 제한적 | ROCm 필요 |

## 🚀 빠른 시작

### 1단계: 저장소 준비
```bash
# 파일들이 있는 디렉토리로 이동
cd /path/to/llm-finetuning

# 실행 권한 부여
chmod +x *.sh
```

### 2단계: 자동 실행 (가장 쉬운 방법)
```bash
# 시스템을 자동 감지하여 최적의 방법으로 실행
./run.sh
```

### 3단계: 결과 확인
```
✅ 훈련 완료 후 확인할 것들:
📁 ./results/        # 모델 체크포인트
📄 training_log_*.log # 훈련 로그
```

## 📁 파일 구조

```
📦 LLM-Fine-tuning/
├── 🐍 Python 파일
│   ├── fine_tuning_llms_with_hugging_face_partial_code.py    # 원본 코드 (주석 포함)
│   └── fine_tuning_llms_apple_silicon_optimized.py          # 애플 실리콘 최적화 버전
│
├── ⚙️ 설정 파일  
│   └── requirements.txt                                      # 패키지 종속성
│
├── 🚀 실행 스크립트
│   ├── run.sh                    # 🎯 마스터 실행 스크립트 (추천)
│   ├── setup_environment.sh      # 환경 설정 스크립트
│   ├── run_apple_silicon.sh      # 애플 실리콘용 실행
│   ├── run_standard.sh           # 표준 실행 (NVIDIA GPU/CPU)
│   └── activate_env.sh           # 환경 활성화 (자동 생성)
│
└── 📚 문서
    └── README.md                 # 이 파일
```

## 🎯 실행 방법

### 방법 1: 자동 실행 (권장) 🌟
```bash
./run.sh
```
시스템을 자동으로 감지하여 최적의 실행 방법을 선택합니다.

### 방법 2: 수동 환경 설정 + 실행
```bash
# 1. 환경 설정
./setup_environment.sh

# 2a. 애플 실리콘인 경우
./run_apple_silicon.sh

# 2b. 다른 시스템인 경우  
./run_standard.sh
```

### 방법 3: 완전 수동 실행
```bash
# 1. 가상환경 생성
python3 -m venv llm_finetuning_env
source llm_finetuning_env/bin/activate

# 2. 패키지 설치
pip install -r requirements.txt

# 3. 스크립트 실행
python fine_tuning_llms_apple_silicon_optimized.py  # 애플 실리콘
# 또는
python fine_tuning_llms_with_hugging_face_partial_code.py  # 표준
```

## 🔧 고급 설정

### 환경 변수 커스터마이징
```bash
# 배치 크기 조정 (메모리에 맞게)
export BATCH_SIZE=2

# 최대 스텝 수 변경  
export MAX_STEPS=200

# 출력 디렉토리 변경
export OUTPUT_DIR="./my_custom_results"
```

### 하이퍼파라미터 수정
Python 파일에서 다음 값들을 수정할 수 있습니다:

```python
# 훈련 설정
per_device_train_batch_size = 4    # 배치 크기
max_steps = 100                    # 훈련 스텝
learning_rate = 2e-5               # 학습률

# LoRA 설정  
r = 32                            # LoRA rank
lora_alpha = 16                   # LoRA 스케일링
lora_dropout = 0.1                # 드롭아웃 비율
```

## ❓ 문제 해결

### 일반적인 문제들

#### 🚨 메모리 부족 오류
```bash
# 해결방법 1: 배치 크기 줄이기
per_device_train_batch_size = 1
gradient_accumulation_steps = 4

# 해결방법 2: 시퀀스 길이 줄이기  
max_seq_length = 256

# 해결방법 3: LoRA rank 줄이기
r = 16
```

#### 🚨 bitsandbytes 설치 실패 (애플 실리콘)
```bash
# 정상적인 현상입니다. 애플 실리콘 버전을 사용하세요:
./run_apple_silicon.sh
```

#### 🚨 MPS 가용하지 않음
```bash
# macOS 12.3+ 및 PyTorch 1.12+ 필요
pip install --upgrade torch torchvision torchaudio
```

#### 🚨 CUDA out of memory
```bash
# GPU 메모리 정리
python -c "import torch; torch.cuda.empty_cache()"

# 또는 시스템 재시작
```

### 로그 확인
```bash
# 최신 훈련 로그 확인
ls -la training_log_*.log | tail -1

# 실시간 로그 모니터링
tail -f training_log_*.log
```

### 시스템 모니터링
```bash
# 애플 실리콘: Activity Monitor 사용
open -a "Activity Monitor"

# NVIDIA GPU: nvidia-smi 사용
watch -n 1 nvidia-smi

# CPU/메모리: htop 사용  
htop
```

## 📊 성능 최적화 팁

### 애플 실리콘 🍎
- **bfloat16** 사용 (기본 설정됨)
- 배치 크기를 메모리에 맞게 조정
- MPS 백엔드 활성화 확인
- 통합 메모리 활용

### NVIDIA GPU 🎮  
- **bitsandbytes** 양자화 활용
- 멀티 GPU 사용 시 `device_map="auto"`
- CUDA 메모리 정리 정기적으로 수행
- Mixed precision 훈련 활성화

### CPU 전용 🖥️
- 더 작은 모델 사용 고려
- 배치 크기를 1로 설정
- 더 많은 시간 허용
- 멀티코어 활용

## 🎓 학습 자료

### 핵심 개념 이해
- **LoRA**: 대형 모델의 효율적 파인튜닝 기법
- **PEFT**: 파라미터 효율적 파인튜닝 프레임워크  
- **SFT**: 지도학습 기반 파인튜닝
- **Quantization**: 메모리 절약을 위한 모델 압축

### 추가 자료
- [Hugging Face Transformers 문서](https://huggingface.co/docs/transformers)
- [PEFT 라이브러리 가이드](https://huggingface.co/docs/peft) 
- [TRL 라이브러리 문서](https://huggingface.co/docs/trl)
- [LoRA 논문](https://arxiv.org/abs/2106.09685)

## 🤝 기여하기

### 이슈 리포트
버그나 개선사항이 있다면 이슈를 생성해 주세요:
- 🐛 **Bug Report**: 오류 상황과 재현 방법
- 💡 **Feature Request**: 새로운 기능 제안
- 📚 **Documentation**: 문서 개선 제안

### 개발 참여
1. Fork 생성
2. Feature 브랜치 생성 (`git checkout -b feature/amazing-feature`)
3. 변경사항 커밋 (`git commit -m 'Add amazing feature'`)
4. 브랜치에 Push (`git push origin feature/amazing-feature`)
5. Pull Request 생성

## 📜 라이선스

이 프로젝트는 교육 목적으로 제작되었습니다. Hugging Face 라이브러리들의 라이선스를 따릅니다.

## 🙏 감사의 글

- **Hugging Face** - 훌륭한 오픈소스 생태계 제공
- **PyTorch Team** - 애플 실리콘 MPS 백엔드 지원  
- **Microsoft** - LoRA 기법 개발
- **Meta** - LLaMA 모델 공개

---

<div align="center">

**🎉 즐거운 LLM 파인튜닝 되세요! 🎉**

Made with ❤️ for the ML Community

</div>