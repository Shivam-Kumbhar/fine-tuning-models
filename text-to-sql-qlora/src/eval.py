"""Evaluate base or LoRA model on data/test.jsonl."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def strip_fences(text: str) -> str:
    return re.sub(r"```(?:sql)?|```", "", text, flags=re.IGNORECASE).strip()


def normalize_sql(text: str) -> str:
    return re.sub(r"\s+", " ", strip_fences(text).rstrip(";")).strip().lower()


def is_valid_sql(user_msg: str, sql: str) -> bool:
    """Validate SQL syntax and column/table names in an in-memory SQLite DB."""
    m = re.search(r"Schema:\s*(.*?)\s*Question:", user_msg, flags=re.DOTALL)
    schema, cleaned = (m.group(1).strip() if m else ""), strip_fences(sql)
    if not schema or not cleaned:
        return False
    with closing(sqlite3.connect(":memory:")) as conn:
        try:
            conn.executescript(schema)
            conn.execute(f"EXPLAIN {cleaned}")
            return True
        except sqlite3.Error:
            return False


@torch.inference_mode()
def evaluate(model, tokenizer, data) -> dict:
    model.eval()
    rows, exact_hits, valid_hits = [], 0, 0

    for row in data:
        msgs = row["messages"]
        prompt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        pred = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        expected = msgs[-1]["content"]
        exact = normalize_sql(pred) == normalize_sql(expected)
        valid = is_valid_sql(msgs[1]["content"], pred)
        exact_hits += exact
        valid_hits += valid
        rows.append({"question": msgs[1]["content"], "expected": expected, "generated": pred, "exact": exact, "valid": valid})

    n = len(rows) or 1
    return {
        "total": len(rows),
        "exact_match_pct": round(100 * exact_hits / n, 2),
        "valid_sql_pct": round(100 * valid_hits / n, 2),
        "results": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--output", default="results/baseline_eval.json")
    args = ap.parse_args()

    data = load_dataset("json", data_files=str(ROOT / "data/test.jsonl"), split="train")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb, device_map={"": 0})
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)

    report = {"model": MODEL_NAME, "adapter": args.adapter, **evaluate(model, tokenizer, data)}
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Total: {report['total']} | Valid SQL: {report['valid_sql_pct']}% | Exact Match: {report['exact_match_pct']}% -> {out}")


if __name__ == "__main__":
    main()
