# 1. 필요한 라이브러리들을 불러옵니다.
# ----------------------------------------
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
import pandas as pd
import os


# 2. 모델 설정 및 현재 컴퓨터 장치(CPU/GPU) 확인
# ----------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"** 현재 실행 장치: {device} (파인튜닝은 GPU 사용 권장) **")

MODEL_NAME = "skt/kogpt2-base-v2"
OUTPUT_DIR = "./kogpt2_finetuned"

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.to(device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # 🚨 IndexError 방지: 토크나이저 크기에 맞게 모델 임베딩 재조정
    model.resize_token_embeddings(len(tokenizer))
    print("✅ 모델 및 토크나이저 로드 완료.")

except Exception as e:
    print(f"모델 로드 중 오류 발생: {e}")
    exit()


# 3. 학습 데이터셋 준비 함수
# ----------------------------------------
def prepare_data_for_finetuning():
    """ 파인튜닝용 한국어 대화 데이터셋 준비 및 토큰화 """

    raw_data = [
        ("안녕하세요, 제 이름은 김한국입니다.", "반갑습니다, 김한국님! 오늘 하루는 어떠셨나요?<|endoftext|>"),
        ("트랜스포머 모델은 무엇인가요?", "트랜스포머는 'Attention is all you need' 논문에서 제안된 신경망 구조입니다.<|endoftext|>"),
        ("오늘 날씨는 어떤가요?", "현재 계신 곳의 날씨를 검색할 수는 없지만, 곧 맑아질 거예요.<|endoftext|>"),
        ("인공지능을 공부하려면 어떻게 시작해야 하나요?", "파이썬과 선형대수학 기초 후 PyTorch나 TensorFlow를 공부하는 걸 추천합니다.<|endoftext|>"),
        ("종료", "다음에 또 만나요! 챗봇을 종료합니다.<|endoftext|>")
    ]

    formatted_texts = [f"사용자: {q} 챗봇: {a}" for q, a in raw_data]
    df = pd.DataFrame({'text': formatted_texts})
    dataset = Dataset.from_pandas(df)

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=512)

    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )

    print("✅ 데이터셋 토크나이징 완료.")
    return tokenized_datasets


# 4. 파인튜닝 실행 함수 (CPU 테스트 설정)
# ----------------------------------------
def run_finetuning(tokenized_datasets):
    print("\n" + "=" * 40)
    print("⚙️ KoGPT2 파인튜닝 시작... (CPU 테스트 설정)")
    print("=" * 40)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        save_steps=500,
        save_total_limit=1,
        logging_dir='./logs',
        logging_steps=10,
        learning_rate=5e-5,
        do_train=True,
        fp16=False
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_datasets
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"\n🎉 파인튜닝 완료! 모델이 '{OUTPUT_DIR}'에 저장되었습니다.")


# 5. Fine-Tuned 모델로 챗봇 실행 함수
# ----------------------------------------
def get_chatbot_response(text, ft_tokenizer, ft_model, ft_device):
    """ 학습된 KoGPT2 모델로 대화 응답 생성 """

    dialogue_template = f"사용자: {text} 챗봇:"
    input_ids = ft_tokenizer.encode(
        dialogue_template,
        return_tensors="pt",
        max_length=512,
        truncation=True
    ).to(ft_device)

    output = ft_model.generate(
        input_ids,
        max_length=len(input_ids[0]) + 80,
        do_sample=True,
        top_k=50,
        temperature=0.9,
        repetition_penalty=1.2,
        pad_token_id=ft_tokenizer.pad_token_id,
        no_repeat_ngram_size=5,
        early_stopping=True
    )

    full_response = ft_tokenizer.decode(output[0], skip_special_tokens=True)
    response_start_tag = "챗봇:"

    if response_start_tag in full_response:
        response = full_response.split(response_start_tag)[1].strip()
    else:
        response = full_response

    response = response.split('\n')[0].strip().replace("<|endoftext|>", "").strip()

    if not response or len(response) < 5:
        return "죄송해요. 뭐라고 대답해야 할지 모르겠어요. 다시 질문해 주시겠어요?"

    return response


# 6. 메인 실행 루프
# ----------------------------------------
if __name__ == "__main__":
    tokenized_datasets = prepare_data_for_finetuning()
    run_finetuning(tokenized_datasets)

    final_model_path = OUTPUT_DIR
    print("-" * 40)
    print(f"** 챗봇 로드 경로: {final_model_path} (파인튜닝된 모델) **")
    print("-" * 40)

    try:
        ft_tokenizer = AutoTokenizer.from_pretrained(final_model_path)
        ft_model = AutoModelForCausalLM.from_pretrained(final_model_path)
        ft_model.to(device)

        if ft_tokenizer.pad_token is None:
            ft_tokenizer.pad_token = ft_tokenizer.eos_token
        ft_tokenizer.padding_side = "left"

    except Exception as e:
        print(f"Fine-Tuned 모델 로드 오류: {e}")
        ft_tokenizer = tokenizer
        ft_model = model

    print("-" * 40)
    print("🤖 KoGPT2 챗봇 시작! (파인튜닝된 모델 사용)")
    print("-" * 40)

    while True:
        try:
            user_input = input("🙋 사용자: ")

            if user_input.lower() == "종료":
                print("👋 챗봇을 종료합니다.")
                break

            print("⏳ 챗봇이 답변을 생각 중입니다...")
            response = get_chatbot_response(user_input, ft_tokenizer, ft_model, device)
            print(f"🤖 챗봇: {response}")
            print("-" * 40)

        except KeyboardInterrupt:
            print("\n👋 챗봇을 종료합니다.")
            break

        except Exception as e:
            print(f"실행 중 오류 발생: {e}")
            break
