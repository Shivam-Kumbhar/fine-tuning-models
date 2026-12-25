from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

# ==== Configuration ====
DATASET_NAME = "b-mc2/sql-create-context"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_TOKENS = 384
SAMPLE_SIZE = 1000  # Stage 1 smoke test; bump to 15000 for Stage 2
SEED = 42
DIR_PATH = Path(__file__).resolve().parent.parent / "data"

SYSTEM_PROMPT = (
    "Convert the user's question into a single valid SQL query "
    "using only the given CREATE TABLE schema. Output SQL only."
)

# 1. Load raw dataset
raw = load_dataset(DATASET_NAME, split="train")
print(f"Raw rows: {len(raw)}")
print("Sample raw row:", raw[0])

# 2. Clean, deduplicate, and format into chat messages
seen = set()


def preprocess_function(examples):
    messages_list = []
    for question, context, answer in zip(
        examples["question"], examples["context"], examples["answer"]
    ):
        question = (question or "").strip()
        context = (context or "").strip()
        answer = (answer or "").strip()
        if not question or not context or not answer:
            continue

        key = (context, question)
        if key in seen:
            continue
        seen.add(key)

        messages_list.append(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Schema:\n{context}\n\nQuestion: {question}"},
                {"role": "assistant", "content": answer},
            ]
        )
    return {"messages": messages_list}


cleaned = raw.map(preprocess_function, batched=True, remove_columns=raw.column_names)
print(f"Cleaned & deduplicated rows: {len(cleaned)}")

# 3. Filter by token length so SQL answers are never truncated mid-query
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def token_length(example):
    """Count how many tokens one formatted chat example uses."""
    # Turn the messages list (system/user/assistant) into the exact prompt string Qwen expects
    text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
    # Convert string -> token IDs and save the count (no extra BOS/EOS since template already adds them)
    return {"n_tokens": len(tokenizer.encode(text, add_special_tokens=False))}


# Measure token count for every row and store it in a new "n_tokens" column
cleaned = cleaned.map(token_length)
# Sort all lengths from shortest to longest so we can check percentiles
lengths = sorted(cleaned["n_tokens"])
n = len(lengths)
# p50 = median (half of rows are shorter), p90 = 90% are shorter, p99 = 99% are shorter, max = longest row
print(
    f"Token lengths -> p50: {lengths[n // 2]} | p90: {lengths[int(n * 0.9)]} | "
    f"p99: {lengths[int(n * 0.99)]} | max: {lengths[-1]}"
)

filtered = cleaned.filter(lambda x: x["n_tokens"] <= MAX_TOKENS).remove_columns(["n_tokens"])
print(f"Rows <= {MAX_TOKENS} tokens: {len(filtered)}")

# 4. Shuffle, slice SAMPLE_SIZE, and 3-way split (80% train / 10% val / 10% test)
shuffled = filtered.shuffle(seed=SEED)
subset = shuffled.select(range(min(SAMPLE_SIZE, len(shuffled))))

first_split = subset.train_test_split(test_size=0.2, seed=SEED)
val_test = first_split["test"].train_test_split(test_size=0.5, seed=SEED)

train_ds = first_split["train"]
val_ds = val_test["train"]
test_ds = val_test["test"]

# 5. Save to project-root data/
DIR_PATH.mkdir(parents=True, exist_ok=True)
train_ds.to_json(DIR_PATH / "train.jsonl", force_ascii=False)
val_ds.to_json(DIR_PATH / "val.jsonl", force_ascii=False)
test_ds.to_json(DIR_PATH / "test.jsonl", force_ascii=False)

print(f"Saved -> train: {len(train_ds)} | val: {len(val_ds)} | test: {len(test_ds)}")
print("Sample formatted row:", train_ds[0])
