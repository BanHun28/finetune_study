#!/usr/bin/env python3
"""
Interactive Model Testing Script
파인튜닝된 모델을 대화식으로 테스트할 수 있는 스크립트
"""

import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
import argparse
import json
import time

class ModelTester:
    def __init__(self, checkpoint_path="./results/checkpoint-100", base_model="NousResearch/Llama-2-7b-chat-hf"):
        """
        모델 테스터 초기화
        
        Args:
            checkpoint_path (str): 파인튜닝된 체크포인트 경로
            base_model (str): 베이스 모델명
        """
        self.checkpoint_path = checkpoint_path
        self.base_model = base_model
        self.device = self._get_device()
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        
    def _get_device(self):
        """최적의 디바이스 선택"""
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    
    def load_model(self):
        """모델과 토크나이저 로드"""
        print(f"🔄 Loading model from {self.checkpoint_path}")
        print(f"📱 Using device: {self.device}")
        
        try:
            # 토크나이저 로드
            self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_path)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # 베이스 모델 로드
            base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                torch_dtype=torch.float16 if self.device.type != "cpu" else torch.float32,
                device_map="auto" if self.device.type != "cpu" else None
            )
            
            # PEFT 어댑터 로드
            self.model = PeftModel.from_pretrained(base_model, self.checkpoint_path)
            
            # 파이프라인 생성
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                torch_dtype=torch.float16 if self.device.type != "cpu" else torch.float32,
                max_length=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1
            )
            
            print("✅ Model loaded successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def generate_response(self, prompt, max_length=300, temperature=0.7, top_p=0.9):
        """텍스트 생성"""
        if self.pipeline is None:
            print("❌ Model not loaded. Please load the model first.")
            return None
        
        try:
            # LLaMA 형식으로 프롬프트 구성
            formatted_prompt = f"<s>[INST] {prompt} [/INST]"
            
            # 생성
            start_time = time.time()
            response = self.pipeline(
                formatted_prompt,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                truncation=True
            )
            end_time = time.time()
            
            # 응답 추출
            generated_text = response[0]['generated_text']
            # 프롬프트 부분 제거
            if formatted_prompt in generated_text:
                answer = generated_text.replace(formatted_prompt, "").strip()
            else:
                answer = generated_text.strip()
            
            return {
                'prompt': prompt,
                'response': answer,
                'generation_time': end_time - start_time,
                'settings': {
                    'max_length': max_length,
                    'temperature': temperature,
                    'top_p': top_p
                }
            }
            
        except Exception as e:
            print(f"❌ Error generating response: {e}")
            return None
    
    def interactive_mode(self):
        """대화형 모드"""
        print("\n" + "="*60)
        print("🤖 Interactive Model Testing Mode")
        print("="*60)
        print("Commands:")
        print("  - Type your question/prompt")
        print("  - 'settings' to change generation parameters")
        print("  - 'save' to save conversation")
        print("  - 'clear' to clear conversation history")
        print("  - 'quit' or 'exit' to quit")
        print("="*60)
        
        conversation = []
        current_settings = {'max_length': 300, 'temperature': 0.7, 'top_p': 0.9}
        
        while True:
            try:
                user_input = input("\n💬 You: ").strip()
                
                if not user_input:
                    continue
                    
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                    
                elif user_input.lower() == 'settings':
                    self._change_settings(current_settings)
                    continue
                    
                elif user_input.lower() == 'save':
                    self._save_conversation(conversation)
                    continue
                    
                elif user_input.lower() == 'clear':
                    conversation.clear()
                    print("🧹 Conversation cleared!")
                    continue
                
                # 응답 생성
                print("🤔 Thinking...")
                result = self.generate_response(
                    user_input,
                    max_length=current_settings['max_length'],
                    temperature=current_settings['temperature'],
                    top_p=current_settings['top_p']
                )
                
                if result:
                    print(f"🤖 Bot: {result['response']}")
                    print(f"⏱️ Generation time: {result['generation_time']:.2f}s")
                    
                    # 대화 기록
                    conversation.append({
                        'user': user_input,
                        'bot': result['response'],
                        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
                        'generation_time': result['generation_time']
                    })
                else:
                    print("❌ Failed to generate response")
                    
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def _change_settings(self, current_settings):
        """설정 변경"""
        print("\n📝 Current settings:")
        for key, value in current_settings.items():
            print(f"  {key}: {value}")
        
        print("\nChange settings (press Enter to keep current):")
        
        # Max length
        new_max_length = input(f"Max length ({current_settings['max_length']}): ").strip()
        if new_max_length:
            try:
                current_settings['max_length'] = int(new_max_length)
            except ValueError:
                print("Invalid value for max_length")
        
        # Temperature
        new_temperature = input(f"Temperature ({current_settings['temperature']}): ").strip()
        if new_temperature:
            try:
                current_settings['temperature'] = float(new_temperature)
            except ValueError:
                print("Invalid value for temperature")
        
        # Top-p
        new_top_p = input(f"Top-p ({current_settings['top_p']}): ").strip()
        if new_top_p:
            try:
                current_settings['top_p'] = float(new_top_p)
            except ValueError:
                print("Invalid value for top_p")
        
        print("✅ Settings updated!")
    
    def _save_conversation(self, conversation):
        """대화 저장"""
        if not conversation:
            print("📭 No conversation to save!")
            return
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"conversation_{timestamp}.json"
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(conversation, f, ensure_ascii=False, indent=2)
            print(f"💾 Conversation saved to {filename}")
        except Exception as e:
            print(f"❌ Error saving conversation: {e}")
    
    def batch_test(self, test_prompts):
        """배치 테스트"""
        print(f"\n🧪 Running batch test with {len(test_prompts)} prompts...")
        results = []
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\n[{i}/{len(test_prompts)}] Testing: {prompt[:50]}...")
            result = self.generate_response(prompt)
            
            if result:
                results.append(result)
                print(f"✅ Generated ({result['generation_time']:.2f}s)")
            else:
                print("❌ Failed")
        
        return results

def main():
    parser = argparse.ArgumentParser(description="Interactive Model Testing")
    parser.add_argument("--checkpoint", default="./results/checkpoint-100", 
                       help="Path to the fine-tuned checkpoint")
    parser.add_argument("--base-model", default="NousResearch/Llama-2-7b-chat-hf",
                       help="Base model name")
    parser.add_argument("--batch-test", action="store_true",
                       help="Run batch test instead of interactive mode")
    
    args = parser.parse_args()
    
    # 체크포인트 존재 확인
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        print("Available checkpoints:")
        results_dir = "./results"
        if os.path.exists(results_dir):
            for item in os.listdir(results_dir):
                if item.startswith("checkpoint-"):
                    print(f"  - {os.path.join(results_dir, item)}")
        return
    
    # 모델 테스터 초기화
    tester = ModelTester(args.checkpoint, args.base_model)
    
    # 모델 로드
    if not tester.load_model():
        return
    
    if args.batch_test:
        # 배치 테스트
        test_prompts = [
            "What is artificial intelligence?",
            "Explain machine learning in simple terms",
            "What are the benefits of renewable energy?",
            "How does photosynthesis work?",
            "What is the difference between bacteria and viruses?"
        ]
        
        results = tester.batch_test(test_prompts)
        
        # 결과 저장
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_file = f"batch_test_results_{timestamp}.json"
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 Results saved to {results_file}")
        
    else:
        # 대화형 모드
        tester.interactive_mode()

if __name__ == "__main__":
    main()