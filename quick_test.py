#!/usr/bin/env python3
"""
Quick Model Test Script
파인튜닝된 모델을 빠르게 테스트하는 간단한 스크립트
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
import time

def main():
    print("🚀 Quick Model Test")
    print("="*50)
    
    # 설정
    checkpoint_path = "./results/checkpoint-100"
    base_model = "NousResearch/Llama-2-7b-chat-hf"
    
    # 디바이스 선택
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("🎮 Using CUDA GPU")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("🍎 Using Apple Silicon MPS")
    else:
        device = torch.device("cpu")
        print("🖥️  Using CPU")
    
    try:
        print("🔄 Loading model...")
        
        # 토크나이저 로드
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 베이스 모델 로드
        base_model_loaded = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16 if device.type != "cpu" else torch.float32,
            device_map="auto" if device.type != "cpu" else None
        )
        
        # PEFT 어댑터 로드
        model = PeftModel.from_pretrained(base_model_loaded, checkpoint_path)
        
        print("✅ Model loaded successfully!")
        
        # 파이프라인 생성 (디바이스 파라미터 제거)
        text_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            torch_dtype=torch.float16 if device.type != "cpu" else torch.float32,
            max_length=300,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
        
        print("✅ Pipeline created successfully!")
        
        # 테스트 프롬프트들
        test_prompts = [
            "What is artificial intelligence?",
            "Explain the benefits of renewable energy",
            "How does machine learning work?",
        ]
        
        print("\n🧪 Running tests...")
        print("="*50)
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\n[Test {i}] Prompt: {prompt}")
            print("-" * 40)
            
            # 생성 시작
            start_time = time.time()
            formatted_prompt = f"<s>[INST] {prompt} [/INST]"
            
            try:
                response = text_pipeline(
                    formatted_prompt,
                    max_length=300,
                    truncation=True
                )
                
                end_time = time.time()
                generation_time = end_time - start_time
                
                # 응답 추출
                generated_text = response[0]['generated_text']
                if formatted_prompt in generated_text:
                    answer = generated_text.replace(formatted_prompt, "").strip()
                else:
                    answer = generated_text.strip()
                
                print(f"🤖 Response: {answer}")
                print(f"⏱️ Generation time: {generation_time:.2f}s")
                
            except Exception as e:
                print(f"❌ Error generating response: {e}")
        
        print("\n🎉 Quick test completed!")
        print("\n💡 For interactive testing, run: ./test_model.sh")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n💡 Make sure you have completed fine-tuning first.")
        print("💡 Check if the checkpoint path exists: ./results/checkpoint-100")

if __name__ == "__main__":
    main()