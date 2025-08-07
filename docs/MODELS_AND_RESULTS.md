# 🤖 모델 및 결과 설명

## 📚 사용된 모델

### 기본 모델: LLaMA-2-7B
- **모델명**: `NousResearch/Llama-2-7b-chat-hf`
- **파라미터**: 70억 개
- **아키텍처**: Transformer 기반 자기회귀 언어 모델
- **특징**:
  - Meta에서 개발한 오픈소스 LLM
  - 채팅에 최적화된 버전
  - 상업적 사용 가능 (조건부)

### 파인튜닝 베이스: aboonaji/llama2finetune-v2
- **용도**: 파인튜닝을 위해 준비된 LLaMA-2 버전
- **최적화**: 
  - 토크나이저 사전 설정
  - 학습에 적합한 설정값
  - Hugging Face Hub 통합

### 데이터셋: wiki_medical_terms_llam2_format
- **출처**: `aboonaji/wiki_medical_terms_llam2_format`
- **도메인**: 의료 용어 및 설명
- **형식**: LLaMA-2 instruction 형식
- **크기**: 약 6,861개 샘플
- **특징**:
  - 위키피디아 기반 의료 정보
  - 질문-답변 쌍으로 구성
  - 전문 의료 용어 포함

---

## 🎯 파인튜닝 기법

### LoRA (Low-Rank Adaptation)
파라미터 효율적 파인튜닝을 위한 핵심 기술

**설정값**:
```python
LoraConfig(
    task_type = "CAUSAL_LM",  # 인과적 언어 모델링
    r = 64,                    # LoRA rank (압축 차원)
    lora_alpha = 16,           # 스케일링 파라미터
    lora_dropout = 0.1         # 정규화를 위한 드롭아웃
)
```

**장점**:
- 전체 모델의 0.1% 미만 파라미터만 학습
- 원본 모델 보존
- 빠른 학습 및 적은 메모리 사용

### SFT (Supervised Fine-Tuning)
지도학습 기반 파인튜닝

**특징**:
- TRL 라이브러리의 SFTTrainer 사용
- 자동 데이터 처리 및 배치 생성
- 효율적인 그라디언트 누적

---

## 📊 학습 설정

### 하이퍼파라미터

| 파라미터 | 표준 버전 | Apple Silicon | 설명 |
|---------|----------|---------------|------|
| Batch Size | 4 | 2 | GPU 메모리에 따라 조정 |
| Learning Rate | 2e-5 | 2e-5 | Adam 옵티마이저 학습률 |
| Max Steps | 100 | 100 | 총 학습 스텝 |
| Max Sequence Length | 1024 | 512 | 최대 토큰 길이 |
| Gradient Accumulation | 1 | 2 | 실효 배치 크기 증가 |
| FP16 | ✅ | ❌ | 반정밀도 학습 |
| BF16 | ❌ | ❌ | Brain Float 16 (MPS 미지원) |

### 최적화 기법

**표준 버전 (NVIDIA GPU)**:
- 4bit 양자화 (bitsandbytes)
- CUDA 가속
- Mixed precision training

**Apple Silicon 버전**:
- MPS 백엔드 활용
- Float16 정밀도
- 통합 메모리 최적화

---

## 📈 체크포인트 구조

### checkpoint-50/ & checkpoint-100/
각 체크포인트 디렉토리 내용:

```
checkpoint-{step}/
├── adapter_model.safetensors    # LoRA 가중치
├── adapter_config.json          # LoRA 설정
├── tokenizer.json              # 토크나이저 설정
├── tokenizer_config.json       # 토크나이저 구성
├── special_tokens_map.json     # 특수 토큰 매핑
├── trainer_state.json          # 트레이너 상태
├── training_args.bin           # 학습 인자
├── optimizer.pt                # 옵티마이저 상태
├── scheduler.pt                # 스케줄러 상태
└── rng_state.pth              # 난수 생성기 상태
```

**중요 파일**:
- `adapter_model.safetensors`: 실제 학습된 LoRA 가중치
- `trainer_state.json`: 학습 메트릭 및 진행 상황

---

## 🔬 성능 평가

### 테스트 프롬프트 예시
```python
"Please tell me about Ascariasis"  # 의료 용어 테스트
"What are the symptoms of diabetes?"  # 증상 관련 질문
"Explain the treatment for hypertension"  # 치료법 설명
```

### 평가 메트릭

**학습 손실 (Training Loss)**:
- 초기: ~2.5
- 50 스텝: ~1.8
- 100 스텝: ~1.65
- 목표: < 1.5

**추론 성능**:
- 응답 시간: 2-5초 (하드웨어 의존)
- 토큰 생성 속도: 10-30 tokens/sec
- 메모리 사용: 4-8GB VRAM

---

## 📝 결과 분석

### logs/detailed_analysis_*.json 구조
```json
{
  "timestamp": "2025-08-07 16:21:31",
  "original_model": {
    "response": "원본 모델 응답...",
    "time": 3.2,
    "tokens": 256
  },
  "finetuned_model": {
    "response": "파인튜닝 모델 응답...",
    "time": 2.8,
    "tokens": 256
  },
  "comparison": {
    "response_similarity": 0.75,
    "speed_improvement": "12.5%",
    "domain_accuracy": "improved"
  }
}
```

### 개선 사항
1. **도메인 특화성**: 의료 용어 정확도 향상
2. **응답 일관성**: 형식화된 답변 생성
3. **추론 속도**: LoRA로 인한 속도 개선
4. **메모리 효율**: 양자화로 메모리 사용 감소

---

## 🚀 모델 사용하기

### 체크포인트 로드
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# 기본 모델 로드
base_model = AutoModelForCausalLM.from_pretrained(
    "NousResearch/Llama-2-7b-chat-hf",
    torch_dtype=torch.float16,
    device_map="auto"
)

# LoRA 어댑터 로드
model = PeftModel.from_pretrained(
    base_model,
    "./results/checkpoint-100/"
)

# 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(
    "./results/checkpoint-100/"
)
```

### 추론 실행
```python
from transformers import pipeline

# 파이프라인 생성
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_length=300,
    temperature=0.7,
    top_p=0.9
)

# 생성
prompt = "Tell me about diabetes"
response = pipe(f"<s>[INST] {prompt} [/INST]")
print(response[0]['generated_text'])
```

---

## 💡 최적화 팁

### 더 나은 결과를 위해
1. **학습 스텝 증가**: 200-500 스텝으로 확장
2. **데이터셋 확장**: 더 많은 의료 데이터 추가
3. **LoRA rank 조정**: r=128로 증가 (메모리 허용 시)
4. **학습률 스케줄링**: Cosine annealing 적용
5. **검증 세트 추가**: 과적합 방지

### 프로덕션 배포
1. **모델 병합**: LoRA를 기본 모델에 병합
2. **양자화**: GGUF 형식으로 변환
3. **최적화**: TensorRT 또는 ONNX 변환
4. **API 서빙**: FastAPI + vLLM 사용