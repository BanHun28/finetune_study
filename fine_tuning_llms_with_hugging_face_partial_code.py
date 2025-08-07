# Fine-Tuning LLMs with Hugging Face

# Step 1: Installing and importing the libraries

# 필요한 라이브러리 설치 명령어 (한 번만 실행하면 됨)
# !pip install -q accelerate==0.21.0 peft==0.4.0 bitsandbytes==0.40.2 transformers==4.31.0 trl==0.4.7
# !pip install huggingface_hub

# 필수 라이브러리 임포트
import torch                           # PyTorch 딥러닝 프레임워크 - 텐서 연산과 모델 실행을 담당
from trl import SFTTrainer            # TRL 라이브러리의 SFTTrainer - Supervised Fine-Tuning을 위한 트레이너 클래스
from peft import LoraConfig           # PEFT 라이브러리의 LoraConfig - 파라미터 효율적 파인튜닝을 위한 LoRA 설정
from datasets import load_dataset     # Hugging Face Datasets - 데이터셋 로딩 및 처리
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, pipeline)
# AutoModelForCausalLM: 인과적 언어 모델 (GPT와 같은 텍스트 생성 모델)
# AutoTokenizer: 텍스트를 모델이 이해할 수 있는 토큰으로 변환
# BitsAndBytesConfig: 모델 양자화(quantization)를 위한 설정 - 메모리 사용량 절약
# TrainingArguments: 모델 훈련에 필요한 하이퍼파라미터 설정
# pipeline: 추론(inference)을 위한 간편한 파이프라인 인터페이스

# Step 2: Loading the model

# 사전 훈련된 LLaMA 모델 로딩 (메모리 효율성을 위해 4bit 양자화 적용)
llama_model = AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path = "aboonaji/llama2finetune-v2",    # Hugging Face Hub에서 모델 다운로드
    quantization_config = BitsAndBytesConfig(                       # 양자화 설정으로 메모리 사용량 대폭 절약
        load_in_4bit = True,                                         # 4bit 정밀도로 모델 로딩 (원본 32bit → 4bit)
        bnb_4bit_compute_dtype = getattr(torch, "float16"),          # 연산 시에는 float16 사용 (속도와 정확도 균형)
        bnb_4bit_quant_type = "nf4"                                  # NF4 양자화 방식 (정규분포에 최적화된 4bit 양자화)
    )
)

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

# Step 4: Setting the training arguments

# 훈련 하이퍼파라미터 설정 (모델이 어떻게 학습할지 결정하는 중요한 설정들)
training_arguments = TrainingArguments(
    output_dir = "./results",                    # 모델 체크포인트와 로그를 저장할 디렉토리
    per_device_train_batch_size = 4,            # GPU당 배치 크기 (메모리에 따라 조절 - 클수록 빠르지만 메모리 많이 사용)
    max_steps = 100                             # 총 훈련 스텝 수 (에폭 대신 스텝으로 제어 - 작은 값은 빠른 실험용)
)

# Step 5: Creating the Supervised Fine-Tuning trainer

# SFT(Supervised Fine-Tuning) 트레이너 설정 - 지도학습 방식으로 모델 파인튜닝
llama_sft_trainer = SFTTrainer(
    model = llama_model,                                                    # 파인튜닝할 모델
    args = training_arguments,                                              # 앞서 정의한 훈련 파라미터
    train_dataset = load_dataset(                                           # 훈련 데이터셋 로딩
        path = "aboonaji/wiki_medical_terms_llam2_format",                  # 의료 용어 위키 데이터셋 (LLaMA2 형식)
        split = "train"                                                     # 훈련용 데이터만 사용
    ),
    tokenizer = llama_tokenizer,                                            # 텍스트 토큰화를 위한 토크나이저
    peft_config = LoraConfig(                                               # PEFT LoRA 설정 (효율적 파인튜닝)
        task_type = "CAUSAL_LM",                                           # 인과적 언어 모델링 태스크
        r = 64,                                                            # LoRA rank (낮을수록 효율적, 높을수록 표현력 증가)
        lora_alpha = 16,                                                   # LoRA 스케일링 파라미터 (학습률과 유사한 역할)
        lora_dropout = 0.1                                                 # 과적합 방지를 위한 드롭아웃 비율
    ),
    dataset_text_field = "text"                                            # 데이터셋에서 실제 텍스트가 들어있는 컬럼 이름
)

# Step 6: Training the model

# 모델 훈련 시작 - 설정된 파라미터대로 파인튜닝 진행
# 이 과정에서 의료 용어 데이터를 학습하여 모델이 의료 도메인에 특화되도록 함
llama_sft_trainer.train()

# Step 7: Chatting with the model

# 사용자 질문 정의 (의료 용어인 "회충증"에 대한 질문)
user_prompt = "Please tell me about Ascariasis"

# 텍스트 생성 파이프라인 생성 - 훈련된 모델로 추론 수행
text_generation_pipeline = pipeline(
    task = "text-generation",                  # 텍스트 생성 태스크
    model = llama_model,                       # 파인튜닝된 모델 사용
    tokenizer = llama_tokenizer,               # 해당 모델의 토크나이저
    max_length = 300                           # 생성할 최대 토큰 수 (길이 제한)
)

# LLaMA2 Chat 형식으로 프롬프트 구성하여 모델에 질문
# <s>[INST] ... [/INST] 형식은 LLaMA2의 표준 대화 형식
model_answer = text_generation_pipeline(f"<s>[INST] {user_prompt} [/INST]")

# 생성된 텍스트 출력 (모델의 답변 확인)
print(model_answer[0]['generated_text'])