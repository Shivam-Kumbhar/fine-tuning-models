# Text-to-SQL QLoRA (`Qwen/Qwen2.5-0.5B-Instruct`)

A lean, locally trained **4-bit QLoRA** Text-to-SQL model fine-tuned on **`b-mc2/sql-create-context`** using a **4 GB RTX 3050 Laptop GPU** (`~3.7 GiB` usable VRAM) with **completion-only `-100` loss masking** and automated SQLite validation.

---

## Where This Fine-Tuned Model Can Be Used

- **Private / local SQL assistant for developers & analysts:** Convert plain-English questions + `CREATE TABLE` schemas into SQL directly on-device — no internal database schemas sent to third-party cloud APIs, zero per-query API cost.
- **Internal BI & reporting tools:** Draft starter `SELECT` / `COUNT` / `WHERE` queries for product managers, ops, or non-SQL teammates.
- **CLI & IDE helpers:** Drop into developer scripts or local editor workflows for fast query drafting.
- **Low-resource / edge environments:** The saved LoRA adapter is only **`8.3 MB`** on top of a `0.5B` 4-bit base model.

> **Production caveat:** This is a **Stage 1 (`800` training rows)** adapter for drafting/query assistance, not a drop-in autonomous database agent. Before running generated SQL against a real database, always enforce a **read-only DB user**, block destructive statements (`DROP` / `DELETE` / `UPDATE`), and validate queries against the live schema (like `is_valid_sql` in `src/eval.py`).

---

## Dataset

- **Source:** [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) (`78,577` raw rows -> `78,576` deduplicated; `p50=100`, `p90=124`, `p99=159`, `max=478` tokens; `78,574 <= 384` tokens).
- **Stage 1 split (`seed=42`, shuffled):** `800` train / `100` val / `100` held-out test (`data/test.jsonl` is never touched during training).

---

## Stage 1 Benchmark Results (`100` unseen `test.jsonl` rows)

| Model | Valid SQL (`sqlite3 EXPLAIN`) | Exact Match | Invalid SQL |
|---|---|---|---|
| **Base (`Qwen/Qwen2.5-0.5B-Instruct`)** | `89.0%` (`89/100`) | `3.0%` (`3/100`) | `11` |
| **Base + LoRA v1 (`800` rows, `8.3 MB`)** | **`97.0%` (`97/100`)** | **`60.0%` (`60/100`)** | **`3`** |
| **Delta** | **`+8.0%`** | **`+57.0%` (`20×` jump)** | **`-8`** |

- **Remaining errors (`40`):** `37` valid SQL with different aggregation/column/literal vs `3` invalid SQL.
- **Honest note:** Part of the `3% -> 60%` exact-match gain comes from learning the dataset's formatting/quoting convention (`'single'` -> `"double"` quotes), and part comes from genuine SQL accuracy gains (`11 -> 3` invalid SQL).

Raw evaluation outputs are saved in [`results/baseline_eval.json`](results/baseline_eval.json) and [`results/lora_v1_eval.json`](results/lora_v1_eval.json).

---

## Live Example (Unseen Schema)

- **Schema:** `CREATE TABLE employees (id INTEGER, name VARCHAR, dept VARCHAR, salary INTEGER)`
- **Question:** `List names of employees in Engineering earning over 90000`
- **Output:**
  ```sql
  SELECT name FROM employees WHERE dept = "Engineering" AND salary > 90000
  ```
- **SQLite check:** `Valid SQL: True`

---

## Training Setup

- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct` (4-bit NF4, `bfloat16` compute, double quant)
- **LoRA:** `r=16`, `lora_alpha=32`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`, `dropout=0.05`
- **Loss masking:** Completion-only (`labels = -100` on system + user prompt tokens; trains only on the SQL answer)
- **Hardware-safe args (`3.7 GiB` VRAM):** `per_device_train_batch_size=1`, `per_device_eval_batch_size=1`, `gradient_accumulation_steps=8`, `activation_checkpointing=True`, `bf16=True`, `cosine` LR (`2e-4`, `warmup_steps=15`), `3` epochs, `load_best_model_at_end=True`

---

## How to Reproduce

```bash
uv init --bare
uv add torch transformers datasets peft trl bitsandbytes accelerate

# 1. Clean, dedupe, filter (<=384 tokens), and split 800 / 100 / 100
uv run src/prepare_data.py

# 2. Baseline evaluation BEFORE training
uv run src/eval.py --output results/baseline_eval.json

# 3. 4-bit QLoRA SFT training
uv run src/train.py

# 4. Evaluate fine-tuned adapter on the same 100 held-out test rows
uv run src/eval.py --adapter outputs/sql-lora-v1 --output results/lora_v1_eval.json

# 5. Interactive CLI
uv run src/infer.py
```

*(To run Stage 2 on `15,000` rows, update `SAMPLE_SIZE` in `src/prepare_data.py` and re-run.)*
