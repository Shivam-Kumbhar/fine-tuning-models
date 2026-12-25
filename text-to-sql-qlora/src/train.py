"""4-bit QLoRA SFT training for Text-to-SQL with completion-only loss masking."""

from pathlib import Path

import torch
from datasets import load_dataset
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
OUT_DIR = ROOT / "outputs/sql-lora-v1"
MAX_TOKENS = 384


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_completion_only(example):
        """Mask system/user prompt tokens with -100 so loss only trains on SQL output."""
        msgs = example["messages"]
        prompt_text = tokenizer.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True
        )
        full_text = tokenizer.apply_chat_template(msgs, tokenize=False)

        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = tokenizer.encode(
            full_text, add_special_tokens=False, truncation=True, max_length=MAX_TOKENS
        )
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        }

    # Load & tokenize pre-split datasets (test.jsonl is never touched here)
    train_ds = load_dataset("json", data_files=str(ROOT / "data/train.jsonl"), split="train")
    val_ds = load_dataset("json", data_files=str(ROOT / "data/val.jsonl"), split="train")
    train_ds = train_ds.map(tokenize_completion_only, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(tokenize_completion_only, remove_columns=val_ds.column_names)

    # Sanity check: print ONLY the unmasked tokens (should be the SQL answer only)
    unmasked = [t for t in train_ds[0]["labels"] if t != -100]
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    print("Unmasked target (row 0):", repr(tokenizer.decode(unmasked)))

    # Load 4-bit base model & attach LoRA
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb_config, device_map={"": 0}
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Train (explicit per_device_eval_batch_size=1 prevents eval OOM on 3.7 GB VRAM)
    training_args = TrainingArguments(
        output_dir=str(OUT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        bf16=True,
        activation_checkpointing=True,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="steps",
        save_steps=25,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=10,
        report_to="none",
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, pad_to_multiple_of=8, return_tensors="pt"
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
    )
    trainer.train()

    model.save_pretrained(str(OUT_DIR))
    tokenizer.save_pretrained(str(OUT_DIR))
    print(f"Saved best LoRA adapter -> {OUT_DIR}")


if __name__ == "__main__":
    main()
