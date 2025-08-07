#!/usr/bin/env python3
"""
Compare fine-tuned model vs original model
파인튜닝된 모델과 원본 모델 비교
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
import time
import argparse
import json
import os

def test_original_model():
    """원본 모델 테스트"""
    print("🔵 Testing Original Model (NousResearch/Llama-2-7b-chat-hf)")
    print("="*60)
    
    try:
        # 디바이스 설정
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        
        # 원본 모델 로드
        tokenizer = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-chat-hf")
        model = AutoModelForCausalLM.from_pretrained(
            "NousResearch/Llama-2-7b-chat-hf",
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 파이프라인 생성
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            torch_dtype=torch.float16,
            max_length=300,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
        
        # 테스트 프롬프트
        prompt = "Please tell me about Ascariasis"
        formatted_prompt = f"<s>[INST] {prompt} [/INST]"
        
        print(f"Prompt: {prompt}")
        print("-" * 40)
        
        start_time = time.time()
        response = pipe(formatted_prompt, max_length=300, truncation=True)
        end_time = time.time()
        
        generated_text = response[0]['generated_text']
        if formatted_prompt in generated_text:
            answer = generated_text.replace(formatted_prompt, "").strip()
        else:
            answer = generated_text.strip()
        
        print(f"🤖 Original Model Response:")
        print(answer)
        print(f"\n⏱️ Generation time: {end_time - start_time:.2f}s")
        
    except Exception as e:
        print(f"❌ Error testing original model: {e}")

def test_finetuned_model():
    """파인튜닝된 모델 테스트"""
    print("\n🟢 Testing Fine-tuned Model")
    print("="*60)
    
    try:
        checkpoint_path = "./results/checkpoint-100"
        base_model = "NousResearch/Llama-2-7b-chat-hf"
        
        # 토크나이저 로드
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 베이스 모델 로드
        base_model_loaded = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # PEFT 어댑터 로드
        model = PeftModel.from_pretrained(base_model_loaded, checkpoint_path)
        
        # 파이프라인 생성
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            torch_dtype=torch.float16,
            max_length=300,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
        
        # 테스트 프롬프트
        prompt = "Please tell me about Ascariasis"
        formatted_prompt = f"<s>[INST] {prompt} [/INST]"
        
        print(f"Prompt: {prompt}")
        print("-" * 40)
        
        start_time = time.time()
        response = pipe(formatted_prompt, max_length=300, truncation=True)
        end_time = time.time()
        
        generated_text = response[0]['generated_text']
        if formatted_prompt in generated_text:
            answer = generated_text.replace(formatted_prompt, "").strip()
        else:
            answer = generated_text.strip()
        
        print(f"🤖 Fine-tuned Model Response:")
        print(answer)
        print(f"\n⏱️ Generation time: {end_time - start_time:.2f}s")
        
    except Exception as e:
        print(f"❌ Error testing fine-tuned model: {e}")

def quick_comparison(checkpoint_path):
    """빠른 비교 - 미리 정의된 프롬프트들로 테스트"""
    print("🚀 Quick Comparison Mode")
    print("="*60)
    
    test_prompts = [
        "What is diabetes?",
        "Explain hypertension",
        "Tell me about COVID-19 symptoms",
        "What causes heart disease?",
        "Describe pneumonia treatment"
    ]
    
    print("📋 Testing with medical prompts...")
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n[Test {i}/{len(test_prompts)}] {prompt}")
        print("-" * 50)
        
        # 파인튜닝된 모델로만 테스트 (메모리 절약)
        try:
            result = test_single_prompt_finetuned(prompt, checkpoint_path)
            if result:
                print(f"🤖 Response: {result['response'][:200]}...")
                print(f"⏱️ Time: {result['generation_time']:.2f}s")
            else:
                print("❌ Failed to generate response")
        except Exception as e:
            print(f"❌ Error: {e}")

def interactive_comparison(checkpoint_path):
    """대화형 비교"""
    print("💬 Interactive Comparison Mode")
    print("="*60)
    print("Enter prompts to compare responses")
    print("Commands: 'quit' to exit")
    print("-" * 60)
    
    results = []
    
    while True:
        prompt = input("\n💬 Enter prompt: ").strip()
        
        if not prompt or prompt.lower() in ['quit', 'exit', 'q']:
            break
            
        print(f"\n🔄 Testing: {prompt}")
        print("-" * 40)
        
        try:
            result = test_single_prompt_finetuned(prompt, checkpoint_path)
            if result:
                print(f"🤖 Fine-tuned Response:")
                print(result['response'])
                print(f"\n⏱️ Generation time: {result['generation_time']:.2f}s")
                
                results.append({
                    'prompt': prompt,
                    'response': result['response'],
                    'time': result['generation_time']
                })
            else:
                print("❌ Failed to generate response")
                
        except Exception as e:
            print(f"❌ Error: {e}")
    
    # 결과 저장 옵션
    if results:
        save = input("\n💾 Save results to file? (y/N): ").strip().lower()
        if save == 'y':
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"comparison_results_{timestamp}.json"
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"✅ Results saved to {filename}")

def detailed_analysis(checkpoint_path):
    """상세 분석 - 다양한 카테고리의 질문들로 테스트"""
    print("📊 Detailed Analysis Mode")
    print("="*60)
    
    categories = {
        "General Medical": [
            "What is the difference between bacteria and viruses?",
            "Explain how vaccines work",
            "What is antibiotic resistance?"
        ],
        "Specific Diseases": [
            "Tell me about malaria",
            "Explain tuberculosis symptoms and treatment",
            "What is hepatitis B?"
        ],
        "Symptoms & Diagnosis": [
            "What causes chest pain?",
            "How is blood pressure measured?",
            "What are the signs of dehydration?"
        ],
        "Treatment & Prevention": [
            "How can I prevent heart disease?",
            "What are the side effects of chemotherapy?",
            "Explain physical therapy benefits"
        ]
    }
    
    all_results = []
    
    for category, prompts in categories.items():
        print(f"\n📋 Category: {category}")
        print("=" * 50)
        
        category_results = []
        
        for i, prompt in enumerate(prompts, 1):
            print(f"\n[{i}/{len(prompts)}] {prompt}")
            print("-" * 30)
            
            try:
                result = test_single_prompt_finetuned(prompt, checkpoint_path)
                if result:
                    print(f"✅ Generated ({result['generation_time']:.2f}s)")
                    print(f"📝 Preview: {result['response'][:150]}...")
                    
                    category_results.append({
                        'prompt': prompt,
                        'response': result['response'],
                        'time': result['generation_time'],
                        'category': category
                    })
                else:
                    print("❌ Failed")
            except Exception as e:
                print(f"❌ Error: {e}")
        
        all_results.extend(category_results)
        
        # 카테고리별 통계
        if category_results:
            avg_time = sum(r['time'] for r in category_results) / len(category_results)
            avg_length = sum(len(r['response']) for r in category_results) / len(category_results)
            print(f"\n📊 {category} Stats:")
            print(f"   Average time: {avg_time:.2f}s")
            print(f"   Average length: {avg_length:.0f} chars")
    
    # 전체 결과 저장
    if all_results:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"detailed_analysis_{timestamp}.json"
        
        analysis_data = {
            'timestamp': timestamp,
            'checkpoint': checkpoint_path,
            'total_tests': len(all_results),
            'categories': list(categories.keys()),
            'results': all_results,
            'summary': {
                'avg_generation_time': sum(r['time'] for r in all_results) / len(all_results),
                'avg_response_length': sum(len(r['response']) for r in all_results) / len(all_results),
                'total_time': sum(r['time'] for r in all_results)
            }
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(analysis_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 Detailed analysis saved to {filename}")
        print(f"📊 Summary:")
        print(f"   Total tests: {len(all_results)}")
        print(f"   Average time: {analysis_data['summary']['avg_generation_time']:.2f}s")
        print(f"   Average length: {analysis_data['summary']['avg_response_length']:.0f} chars")

# 글로벌 모델 캐시
_model_cache = {}

def get_model_pipeline(checkpoint_path):
    """모델 파이프라인을 캐시에서 가져오거나 새로 생성"""
    if checkpoint_path not in _model_cache:
        try:
            base_model = "NousResearch/Llama-2-7b-chat-hf"
            
            print(f"🔄 Loading model from {checkpoint_path}...")
            
            # 토크나이저 로드
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # 베이스 모델 로드
            base_model_loaded = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            
            # PEFT 어댑터 로드
            model = PeftModel.from_pretrained(base_model_loaded, checkpoint_path)
            
            # 파이프라인 생성
            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                torch_dtype=torch.float16,
                max_length=300,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
            
            _model_cache[checkpoint_path] = pipe
            print("✅ Model loaded and cached!")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return None
    
    return _model_cache[checkpoint_path]

def test_single_prompt_finetuned(prompt, checkpoint_path):
    """단일 프롬프트로 파인튜닝된 모델 테스트"""
    try:
        # 캐시된 파이프라인 가져오기
        pipe = get_model_pipeline(checkpoint_path)
        if pipe is None:
            return None
        
        # 생성
        formatted_prompt = f"<s>[INST] {prompt} [/INST]"
        start_time = time.time()
        response = pipe(formatted_prompt, max_length=300, truncation=True)
        end_time = time.time()
        
        generated_text = response[0]['generated_text']
        if formatted_prompt in generated_text:
            answer = generated_text.replace(formatted_prompt, "").strip()
        else:
            answer = generated_text.strip()
        
        return {
            'prompt': prompt,
            'response': answer,
            'generation_time': end_time - start_time
        }
        
    except Exception as e:
        print(f"Error in test_single_prompt_finetuned: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Model Comparison Tool")
    parser.add_argument("--mode", choices=["quick", "interactive", "detailed"], 
                       default="quick", help="Comparison mode")
    parser.add_argument("--checkpoint", default="./results/checkpoint-100",
                       help="Path to fine-tuned checkpoint")
    
    args = parser.parse_args()
    
    # 체크포인트 존재 확인
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        return
    
    print(f"🔍 Model Comparison Tool")
    print(f"Mode: {args.mode.title()}")
    print(f"Checkpoint: {args.checkpoint}")
    print("="*60)
    
    if args.mode == "quick":
        quick_comparison(args.checkpoint)
    elif args.mode == "interactive":
        interactive_comparison(args.checkpoint)
    elif args.mode == "detailed":
        detailed_analysis(args.checkpoint)
    
    print("\n✅ Comparison completed!")

if __name__ == "__main__":
    main()