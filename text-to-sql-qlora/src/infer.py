"""Interactive Text-to-SQL CLI using a fine-tuned LoRA adapter."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from eval import MODEL_NAME, is_valid_sql

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (
    "Convert the user's question into a single valid SQL query "
    "using only the given CREATE TABLE schema. Output SQL only."
)


@torch.inference_mode()
def generate_sql(model, tokenizer, schema: str, question: str) -> str:
    user_msg = f"Schema:\n{schema}\n\nQuestion: {question}"
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "outputs/sql-lora-v1"))
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb, device_map={"": 0})
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    print("Text-to-SQL ready (type 'quit' to exit)\n")
    while True:
        schema = input("Schema: ").strip()
        if not schema or schema.lower() == "quit":
            break
        question = input("Question: ").strip()
        if not question or question.lower() == "quit":
            break
        sql = generate_sql(model, tokenizer, schema, question)
        valid = is_valid_sql(f"Schema:\n{schema}\n\nQuestion: {question}", sql)
        print(f"\nSQL: {sql}\nValid SQL: {valid}\n")


if __name__ == "__main__":
    main()
