# 📁 프로젝트 구조 설명

## 🎯 프로젝트 개요
이 프로젝트는 Hugging Face 생태계를 활용하여 대규모 언어모델(LLM)을 파인튜닝하는 프로젝트입니다. 
특히 의료 도메인 데이터셋을 사용하여 LLaMA2 모델을 효율적으로 학습시키는 것을 목표로 합니다.

## 🐍 핵심 Python 파일

### 1. `fine_tuning_llms_with_hugging_face_partial_code.py`
- **용도**: 표준 파인튜닝 구현 (원본 코드)
- **특징**: 
  - NVIDIA GPU를 위한 CUDA 가속 지원
  - BitsAndBytesConfig를 통한 4bit 양자화
  - 일반적인 GPU 서버 환경에 최적화
- **사용 대상**: NVIDIA GPU 사용자, Colab, 클라우드 GPU 환경

### 2. `fine_tuning_llms_apple_silicon_optimized.py`
- **용도**: Apple Silicon (M1/M2/M3) 최적화 버전
- **특징**:
  - MPS (Metal Performance Shaders) 백엔드 활용
  - bfloat16 대신 float16 사용 (MPS 호환성)
  - 통합 메모리 아키텍처 최적화
  - bitsandbytes 제외 (Apple Silicon 미지원)
- **사용 대상**: MacBook Pro/Air M1/M2/M3 사용자

### 3. `compare_models.py`
- **용도**: 원본 모델과 파인튜닝된 모델 성능 비교
- **기능**:
  - 동일한 프롬프트에 대한 응답 비교
  - 추론 시간 측정
  - 결과를 JSON 형식으로 저장
  - 상세한 분석 리포트 생성

### 4. `test_model_interactive.py`
- **용도**: 파인튜닝된 모델과 대화형 테스트
- **기능**:
  - 실시간 질의응답 인터페이스
  - 다양한 프롬프트 테스트
  - 'quit' 입력으로 종료

### 5. `quick_test.py`
- **용도**: 빠른 모델 동작 확인
- **기능**:
  - 간단한 추론 테스트
  - 모델 로딩 확인
  - 기본 생성 능력 검증

## 🚀 실행 스크립트

### 메인 스크립트
- **`run.sh`**: 🎯 마스터 실행 스크립트
  - 시스템 자동 감지 (Apple Silicon vs NVIDIA)
  - 최적 실행 방법 자동 선택
  - 대화형 메뉴 제공

### 환경 설정
- **`setup_environment.sh`**: 가상환경 및 패키지 설치
  - Python 가상환경 생성
  - 필요한 패키지 자동 설치
  - 시스템별 최적화 설정

- **`activate_env.sh`**: 가상환경 활성화 헬퍼
  - 자동 생성되는 스크립트
  - 환경 변수 설정

### 플랫폼별 실행
- **`run_apple_silicon.sh`**: Apple Silicon 전용 실행
  - MPS 백엔드 활성화
  - Apple 최적화 스크립트 실행

- **`run_standard.sh`**: 표준 버전 실행
  - NVIDIA GPU 또는 CPU 모드
  - 일반 환경용

### 테스트 스크립트
- **`test_model.sh`**: 모델 테스트 자동화
- **`run_model_comparison.sh`**: 모델 비교 실행

## 📦 설정 파일

### `requirements.txt`
- 모든 필요한 Python 패키지 정의
- 버전 고정으로 재현성 보장
- 주요 패키지:
  - torch (PyTorch)
  - transformers (Hugging Face)
  - peft (LoRA 지원)
  - trl (Supervised Fine-Tuning)
  - accelerate (학습 가속화)
  - bitsandbytes (양자화 - 선택적)

### `Fine_Tuning_LLMs_with_Hugging_Face_Partial_Code.ipynb`
- Jupyter Notebook 형식의 튜토리얼
- 단계별 코드 실행 및 설명
- Google Colab에서 직접 실행 가능

## 📊 출력 디렉토리

### `results/`
- **checkpoint-50/**, **checkpoint-100/**: 학습 체크포인트
  - adapter_model.safetensors: LoRA 어댑터 가중치
  - tokenizer 관련 파일들
  - training_args.bin: 학습 설정
  - optimizer.pt: 옵티마이저 상태 (재학습용)

### `logs/`
- **training_log_*.log**: 학습 과정 로그
- **detailed_analysis_*.json**: 모델 비교 분석 결과

### `llm_finetuning_env/`
- Python 가상환경
- 프로젝트 전용 패키지 설치 위치

## 🔧 주요 기술 스택

1. **LoRA (Low-Rank Adaptation)**
   - 효율적인 파라미터 파인튜닝
   - 전체 모델 대비 1% 미만의 파라미터만 학습

2. **PEFT (Parameter Efficient Fine-Tuning)**
   - Hugging Face의 파인튜닝 프레임워크
   - 메모리 효율적인 학습 지원

3. **SFT (Supervised Fine-Tuning)**
   - 지도학습 기반 파인튜닝
   - 의료 도메인 데이터셋 활용

4. **하드웨어 가속**
   - MPS: Apple Silicon GPU 가속
   - CUDA: NVIDIA GPU 가속
   - 자동 디바이스 매핑

## 💡 사용 팁

- Apple Silicon 사용자는 반드시 `run_apple_silicon.sh` 사용
- NVIDIA GPU 사용자는 `run_standard.sh` 사용
- 처음 실행 시 `run.sh`로 자동 감지 권장
- 메모리 부족 시 배치 크기 조정 (training_arguments)
- 로그 파일로 학습 진행 상황 모니터링