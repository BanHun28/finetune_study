# 🚀 사용 가이드

## 📋 빠른 시작 (3단계)

### 1️⃣ 프로젝트 디렉토리 이동
```bash
cd "/Users/banhun/Library/Mobile Documents/com~apple~CloudDocs/유데미/인공지능/Extra Part - LLMs"
```

### 2️⃣ 실행 권한 부여 (최초 1회)
```bash
chmod +x *.sh
```

### 3️⃣ 자동 실행
```bash
./run.sh
```
시스템을 자동 감지하여 최적의 실행 방법을 선택합니다.

---

## 🖥️ 시스템별 실행 가이드

### 🍎 Apple Silicon (M1/M2/M3)
```bash
# 방법 1: 자동 실행 (권장)
./run.sh
# 1번 옵션 선택

# 방법 2: 직접 실행
./run_apple_silicon.sh
```

**특징:**
- MPS GPU 가속 활용
- 통합 메모리 최적화
- bitsandbytes 없이 실행

### 🎮 NVIDIA GPU
```bash
# 방법 1: 자동 실행 (권장)
./run.sh
# 2번 옵션 선택

# 방법 2: 직접 실행
./run_standard.sh
```

**특징:**
- CUDA 가속 활용
- 4bit 양자화 지원
- 다중 GPU 지원

### 💻 CPU Only
```bash
# 표준 버전 실행 (자동으로 CPU 모드 전환)
./run_standard.sh
```

**주의:**
- 학습 속도가 매우 느림
- 메모리 사용량 증가
- 작은 배치 크기 권장

---

## 🛠️ 환경 설정

### 새로운 환경 설정
```bash
# 환경 설정 스크립트 실행
./setup_environment.sh

# 수동 설정
python3 -m venv llm_finetuning_env
source llm_finetuning_env/bin/activate
pip install -r requirements.txt
```

### 기존 환경 활성화
```bash
source llm_finetuning_env/bin/activate
```

---

## 🧪 모델 테스트

### 대화형 테스트
```bash
# 환경 활성화 후
python test_model_interactive.py
```
- 실시간 질의응답
- 'quit' 입력으로 종료

### 모델 비교
```bash
./run_model_comparison.sh
# 또는
python compare_models.py
```
- 원본 vs 파인튜닝 모델 비교
- 결과는 logs/detailed_analysis_*.json에 저장

### 빠른 테스트
```bash
python quick_test.py
```
- 모델 로딩 확인
- 기본 생성 테스트

---

## ⚙️ 커스터마이징

### 하이퍼파라미터 수정

**Apple Silicon 버전** (`fine_tuning_llms_apple_silicon_optimized.py`):
```python
# 76-89번 줄 수정
training_arguments = TrainingArguments(
    per_device_train_batch_size = 2,  # 메모리에 따라 조정
    max_steps = 100,                   # 학습 스텝 수
    learning_rate = 2e-5,              # 학습률
)
```

**표준 버전** (`fine_tuning_llms_with_hugging_face_partial_code.py`):
```python
# 비슷한 위치에서 수정
per_device_train_batch_size = 4  # GPU 메모리에 따라 조정
```

### LoRA 설정 변경
```python
LoraConfig(
    r = 32,                # LoRA rank (8, 16, 32, 64)
    lora_alpha = 16,       # 스케일링 파라미터
    lora_dropout = 0.1     # 드롭아웃 비율
)
```

---

## 📊 로그 및 결과 확인

### 학습 로그 모니터링
```bash
# 최신 로그 확인
tail -f logs/training_log_*.log

# 특정 로그 보기
cat logs/training_log_20250807_090259.log
```

### 체크포인트 확인
```bash
ls -la results/checkpoint-*/
```

### 분석 결과 보기
```bash
# JSON 형식 결과
cat logs/detailed_analysis_*.json | python -m json.tool
```

---

## 🔍 자주 사용하는 명령어

```bash
# 환경 활성화
source llm_finetuning_env/bin/activate

# 파이썬 버전 확인
python --version

# PyTorch 및 MPS/CUDA 확인
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'MPS: {torch.backends.mps.is_available()}'); print(f'CUDA: {torch.cuda.is_available()}')"

# 패키지 리스트
pip list | grep -E "torch|transformers|peft|trl"

# 디스크 사용량 확인
du -sh results/ llm_finetuning_env/ logs/

# 프로세스 모니터링 (Mac)
top -l 1 | head -20

# GPU 모니터링 (NVIDIA)
nvidia-smi
```

---

## ❗ 문제 해결

### 메모리 부족
```python
# 배치 크기 줄이기
per_device_train_batch_size = 1

# 시퀀스 길이 줄이기
max_seq_length = 256

# LoRA rank 줄이기
r = 16
```

### MPS 관련 오류 (Apple Silicon)
```bash
# PyTorch 업데이트
pip install --upgrade torch torchvision torchaudio

# MPS 비활성화 (CPU 사용)
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

### 권한 오류
```bash
# 실행 권한 부여
chmod +x *.sh

# 소유권 확인
ls -la *.sh
```

---

## 💡 팁

1. **첫 실행은 항상 `./run.sh` 사용** - 시스템 자동 감지
2. **로그 파일 정기 확인** - 학습 진행 상황 모니터링
3. **체크포인트 백업** - 중요한 결과는 별도 보관
4. **배치 크기는 보수적으로** - OOM 에러 방지
5. **Apple Silicon은 float16 사용** - bfloat16 미지원