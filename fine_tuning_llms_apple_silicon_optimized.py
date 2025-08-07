# Fine-Tuning LLMs with Hugging Face - Apple Silicon Optimized Version

# Step 1: Installing and importing the libraries

# 애플 실리콘 최적화된 라이브러리 설치 명령어 (한 번만 실행하면 됨)
# !pip install -q accelerate==0.21.0 peft==0.4.0 transformers==4.31.0 trl==0.4.7
# !pip install huggingface_hub
# 주의: bitsandbytes는 애플 실리콘에서 제한적 지원으로 제외

# 필수 라이브러리 임포트 (애플 실리콘 최적화)
import torch                           # PyTorch 딥러닝 프레임워크 - 애플 실리콘에서 MPS 백엔드 지원
from trl import SFTTrainer            # TRL 라이브러리의 SFTTrainer - Supervised Fine-Tuning을 위한 트레이너 클래스
from peft import LoraConfig           # PEFT 라이브러리의 LoraConfig - 파라미터 효율적 파인튜닝을 위한 LoRA 설정
from datasets import load_dataset     # Hugging Face Datasets - 데이터셋 로딩 및 처리
from transformers import (AutoModelForCausalLM, AutoTokenizer, TrainingArguments, pipeline)
# AutoModelForCausalLM: 인과적 언어 모델 (GPT와 같은 텍스트 생성 모델)
# AutoTokenizer: 텍스트를 모델이 이해할 수 있는 토큰으로 변환
# TrainingArguments: 모델 훈련에 필요한 하이퍼파라미터 설정
# pipeline: 추론(inference)을 위한 간편한 파이프라인 인터페이스
# 주의: BitsAndBytesConfig 제외 (애플 실리콘에서 완전한 지원 부족)

# Step 1.5: Apple Silicon MPS Backend Setup

# MPS(Metal Performance Shaders) 백엔드 가용성 확인 및 설정
# MPS는 애플 실리콘의 GPU를 활용하기 위한 PyTorch 백엔드
if torch.backends.mps.is_available():
    device = torch.device("mps")                    # 애플 실리콘 GPU 사용
    print("✅ MPS backend is available! Using Apple Silicon GPU acceleration.")
elif torch.cuda.is_available():
    device = torch.device("cuda")                   # NVIDIA GPU 사용 (비애플 하드웨어)
    print("✅ CUDA is available! Using NVIDIA GPU.")
else:
    device = torch.device("cpu")                    # CPU 사용 (폴백 옵션)
    print("⚠️  Using CPU - consider using a machine with GPU for better performance.")

# Step 2: Loading the model (Apple Silicon Optimized)

# 사전 훈련된 LLaMA 모델 로딩 (애플 실리콘 최적화)
# bitsandbytes 양자화 대신 torch_dtype과 low_cpu_mem_usage 사용
llama_model = AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path = "aboonaji/llama2finetune-v2",    # Hugging Face Hub에서 모델 다운로드
    torch_dtype = torch.float16,                                     # float16 사용 (애플 실리콘 MPS 지원)
    low_cpu_mem_usage = True,                                        # 메모리 효율적 로딩 (애플의 통합 메모리 구조 활용)
    device_map = "auto",                                             # 자동 디바이스 배치 (MPS 고려)
    trust_remote_code = True                                         # 원격 코드 실행 허용
)

# MPS 디바이스로 모델 이동 (애플 실리콘 GPU 활용)
llama_model = llama_model.to(device)

# 모델 캐시 기능 비활성화 (메모리 절약 및 훈련 시 문제 방지)
llama_model.config.use_cache = False

# 텐서 병렬 처리 설정을 1로 설정 (단일 GPU 사용 시 필요한 설정)
llama_model.config.pretraining_tp = 1

# Step 3: Loading the tokenizer

# 토크나이저 로딩 (텍스트를 모델이 이해할 수 있는 숫자로 변환하는 도구)
llama_tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path = "aboonaji/llama2finetune-v2",   # 모델과 동일한 토크나이저 사용
    trust_remote_code = True                                       # 원격 코드 실행 허용 (커스텀 토크나이저 사용 시 필요)
)

# 패딩 토큰을 EOS 토큰으로 설정 (LLaMA는 기본적으로 pad token이 없음)
# 패딩: 배치 처리 시 서로 다른 길이의 시퀀스를 같은 길이로 맞추는 과정
llama_tokenizer.pad_token = llama_tokenizer.eos_token

# 패딩을 오른쪽에 추가하도록 설정 (일반적으로 생성 모델에서 사용)
# "right": [텍스트][PAD][PAD], "left": [PAD][PAD][텍스트]
llama_tokenizer.padding_side = "right"

# Step 4: Setting the training arguments (Apple Silicon Optimized)

# 훈련 하이퍼파라미터 설정 (애플 실리콘에 최적화된 설정)
training_arguments = TrainingArguments(
    output_dir = "./results",                       # 모델 체크포인트와 로그를 저장할 디렉토리
    per_device_train_batch_size = 2,               # 애플 실리콘 메모리 고려하여 배치 크기 감소
    gradient_accumulation_steps = 2,               # 그라디언트 누적으로 실질적 배치 크기 증가
    max_steps = 100,                               # 총 훈련 스텝 수 (에폭 대신 스텝으로 제어)
    learning_rate = 2e-5,                          # 학습률 (파인튜닝에 적합한 작은 값)
    fp16 = False,                                  # fp16 비활성화 (MPS의 accelerate 미지원)
    bf16 = False,                                  # bf16 비활성화 (MPS에서 미지원)
    logging_steps = 10,                            # 로그 출력 간격
    save_steps = 50,                               # 체크포인트 저장 간격
    warmup_steps = 10,                             # 학습률 워밍업 스텝
    remove_unused_columns = False,                 # 사용하지 않는 컬럼 유지 (SFT에서 권장)
    dataloader_pin_memory = False                  # 애플 실리콘에서는 pin_memory 비활성화 권장
)

# Step 5: Creating the Supervised Fine-Tuning trainer (Apple Silicon Optimized)

# 데이터셋 로딩
dataset = load_dataset(
    path = "aboonaji/wiki_medical_terms_llam2_format",                      # 의료 용어 위키 데이터셋 (LLaMA2 형식)
    split = "train"                                                         # 훈련용 데이터만 사용
)

# 훈련 파라미터 업데이트 (max_length 추가)
training_arguments.max_length = 512                                        # 최대 시퀀스 길이 제한

# SFT(Supervised Fine-Tuning) 트레이너 설정 - 지도학습 방식으로 모델 파인튜닝
# 애플 실리콘에 최적화된 설정으로 구성
llama_sft_trainer = SFTTrainer(
    model = llama_model,                                                    # 파인튜닝할 모델
    args = training_arguments,                                              # 앞서 정의한 훈련 파라미터
    train_dataset = dataset,                                                # 훈련 데이터셋
    processing_class = llama_tokenizer,                                     # 텍스트 토큰화를 위한 토크나이저
    peft_config = LoraConfig(                                               # PEFT LoRA 설정 (애플 실리콘에 최적화)
        task_type = "CAUSAL_LM",                                           # 인과적 언어 모델링 태스크
        r = 32,                                                            # LoRA rank 감소 (메모리 효율성 향상)
        lora_alpha = 16,                                                   # LoRA 스케일링 파라미터
        lora_dropout = 0.1,                                                # 과적합 방지를 위한 드롭아웃 비율
        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]         # 타겟 모듈 명시적 지정
    )
)

# Step 6: Training the model

# 모델 훈련 시작 - 애플 실리콘에 최적화된 설정으로 파인튜닝 진행
# MPS 백엔드를 활용하여 GPU 가속 훈련 수행
print(f"🚀 Starting training on device: {device}")
print(f"📊 Model parameters: {llama_model.num_parameters():,}")

# 훈련 실행
llama_sft_trainer.train()

print("✅ Training completed successfully!")

# Step 7: Chatting with the model (Apple Silicon Optimized)

# 사용자 질문 정의 (의료 용어인 "회충증"에 대한 질문)
user_prompt = "Please tell me about Ascariasis"

# 텍스트 생성 파이프라인 생성 - 애플 실리콘에 최적화된 설정
text_generation_pipeline = pipeline(
    task = "text-generation",                      # 텍스트 생성 태스크
    model = llama_model,                          # 파인튜닝된 모델 사용
    tokenizer = llama_tokenizer,                  # 해당 모델의 토크나이저
    torch_dtype = torch.float16,                  # float16 사용 (MPS 지원)
    max_length = 300,                             # 생성할 최대 토큰 수
    do_sample = True,                             # 샘플링 방식 생성 (더 창의적인 응답)
    temperature = 0.7,                            # 생성 온도 (창의성 조절)
    top_p = 0.9                                   # 누클리어스 샘플링 파라미터
)

# LLaMA2 Chat 형식으로 프롬프트 구성하여 모델에 질문
# <s>[INST] ... [/INST] 형식은 LLaMA2의 표준 대화 형식
model_answer = text_generation_pipeline(f"<s>[INST] {user_prompt} [/INST]")

# 생성된 텍스트 출력 (모델의 답변 확인)
print("🤖 Model Response:")
print("=" * 50)
print(model_answer[0]['generated_text'])
print("=" * 50)

# 메모리 정리 (애플 실리콘 메모리 관리 최적화)
if device.type == 'mps':
    torch.mps.empty_cache()
    print("🧹 MPS cache cleared for memory optimization")