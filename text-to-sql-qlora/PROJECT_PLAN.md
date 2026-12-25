# Project Plan — Domain-Specific Fine-Tuned LLM (Instruction SFT + QLoRA)

> **Folder:** `/home/sweet/Desktop/ai-projects/fine-tunnning-llm-frist-project` *(minor typos in folder name: `tunnning` -> `tuning`, `frist` -> `first`; leave as-is so `.venv` paths don't break).*  
> **Hardware:** Dell G15 5515 · `RTX 3050 Laptop (4,096 MiB total / ~3.7 GiB usable VRAM)` · `14 GiB` usable RAM · `87 GB` free disk · `Python 3.14.10`.

---

## 1. Honest Recommendation: Build a Narrow Tool, NOT a Generic Chatbot

A `0.5B–1.5B` general "know-everything" chatbot will lose badly to free frontier models and hallucinate facts (you already proved this locally on `apple_2022_10k.md` — perplexity dropped `7.08 -> 5.87`, yet it invented `$34.5B` and `$15.6B`).

### Recommended Primary Track: **Text-to-SQL Specialist**
- **Dataset:** `b-mc2/sql-create-context` (`~78,577` rows of `{context: CREATE TABLE ..., question: ..., answer: SELECT ...}`)
- **Why this wins:**
  1. Big, real, clean Instruction SFT dataset (`78K+` rows).
  2. **Objectively measurable** — valid SQL syntax rate + normalized exact-match % (no guessing whether outputs "look good").
  3. Actually useful for **developers and analysts** on a tiny local model (runs privately, zero API cost).
  4. Teaches **every** real industry fine-tuning skill: chat templates, completion-only loss masking, 3-way splits, LoRA tuning, error analysis, merging, and serving.

*(Backup Track if you prefer non-SQL: `Tobi-Bueck/customer-support-tickets` -> structured JSON `{category, priority, reply}` triage bot.)*

---

## 2. Scaling Plan for Your "Good Big Dataset" (Without Killing Your Laptop)

| Stage | Dataset Size | Model | Where to Run | Purpose |
|---|---|---|---|---|
| **Stage 1 — Smoke Test** | `1,000` rows (`800` train / `100` val / `100` test) | `Qwen/Qwen2.5-0.5B-Instruct` | Local RTX 3050 (`~3 min`) | Prove zero OOMs, full end-to-end loop works, baseline score computed |
| **Stage 2 — Serious Local Run** | `10,000–15,000` rows (`12K` train / `1.5K` val / `1.5K` test) | `Qwen/Qwen2.5-0.5B-Instruct` | Local RTX 3050 (`~30–60 min`) | Meaningful jump in SQL accuracy, real error analysis & hyperparameter tuning |
| **Stage 3 — Full Big Run (Optional)** | Full `78,577` rows | `Qwen/Qwen2.5-1.5B-Instruct` or `3B` | **Free Kaggle / Google Colab T4 (`16 GB`)** | Avoids multi-hour laptop thermal throttle; swap `bf16` -> `fp16` on T4 |

> **Honest warning:** Running all `78K` rows locally on a `3.7 GB` laptop RTX 3050 will take several hours and saturate thermals. Prove Stage 1 -> tune Stage 2 locally -> move to a free T4 only if you want all `78K` rows or a `1.5B–3B` model.

---

## 3. System Architecture (End-to-End Pipeline)

```mermaid
flowchart TD
    A["Hugging Face Dataset (b-mc2/sql-create-context, ~78.5K rows)"] --> B["src/prepare_data.py (clean, dedupe, filter length)"]
    B --> C["Shuffled 3-Way Split (seed=42)"]
    C --> D["data/train.jsonl (80%)"]
    C --> E["data/val.jsonl (10%)"]
    C --> F["data/test.jsonl (10% - HELD OUT)"]

    G["Base Model (Qwen/Qwen2.5-0.5B-Instruct, 4-bit NF4)"] --> H["src/eval.py (Baseline BEFORE Training)"]
    F --> H
    H --> I["results/baseline_eval.json (valid SQL %, exact match %)"]

    G --> J["src/train.py (prepare_model_for_kbit_training + LoRA r=16)"]
    D --> K["Completion-Only Masking (mask prompt & pad with -100)"]
    E --> K
    K --> J
    J --> L["Best LoRA Adapter (outputs/sql-lora-v1/)"]

    G --> M["src/eval.py (Base + PeftModel AFTER Training)"]
    L --> M
    F --> M
    M --> N["results/lora_eval.json + error_analysis.md"]
    N --> O["Controlled v2 Iteration (scale 1K -> 15K / tune r, lr)"]
    O -.-> J

    G --> P["src/infer.py (CLI: Schema + Question -> Validated SQL)"]
    L --> P
    L --> Q["Optional: Merge + GGUF Export (LM Studio / FastAPI)"]
```

---

## 4. Target Project Structure

```text
fine-tunnning-llm-frist-project/
├── PROJECT_PLAN.md          # this plan
├── pyproject.toml / uv.lock # managed via uv
├── .gitignore               # ignore .venv/, data/, outputs/, __pycache__/
├── data/
│   ├── train.jsonl          # ONLY used by Trainer
│   ├── val.jsonl            # used during training for eval_loss & checkpoint picking
│   └── test.jsonl           # HELD OUT — touched ONLY by eval.py
├── src/
│   ├── config.py            # model name, paths, LoRA & training hyperparams
│   ├── prepare_data.py      # download, inspect, clean, dedupe, 3-way split, format
│   ├── eval.py              # scores Base vs Base+LoRA on unseen test.jsonl
│   ├── train.py             # 4-bit QLoRA SFT with completion-only loss masking
│   └── infer.py             # interactive CLI: pass schema + question -> SQL
├── outputs/                 # saved LoRA adapters (gitignored)
└── results/                 # saved eval JSON metrics & failure cases
```

---

## 5. End-to-End Execution Checklist

### Phase 0 — Environment Setup
- [ ] Initialize `uv` project and install dependencies (`.venv` is currently **empty** — `torch`, `transformers`, `datasets`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `sqlparse` are all missing):
  ```bash
  cd /home/sweet/Desktop/ai-projects/fine-tunnning-llm-frist-project
  uv init --bare
  uv add torch transformers datasets peft trl bitsandbytes accelerate sqlparse
  ```
  *(Note: `uv` will reuse your cached wheels from `~/.cache/uv` so this should be fast. Verify `torch.cuda.is_available() == True`.)*
- [ ] Add `.gitignore` (`.venv/`, `data/`, `outputs/`, `results/*.jsonl`, `__pycache__/`, `.env`).
- [ ] Note: `Qwen/Qwen2.5-0.5B-Instruct` is different from your cached base `Qwen/Qwen2.5-0.5B` (one-time `~1 GB` download).

### Phase 1 — Data Inspection & Preparation (`src/prepare_data.py`)
- [ ] Load `b-mc2/sql-create-context` (check schema, null/empty rows, duplicates, max character/token lengths).
- [ ] Drop empty/malformed rows, duplicates, and ultra-long schemas exceeding `max_length` (`384` or `512` tokens) so examples aren't silently truncated mid-SQL!
- [ ] Print **token length distribution** (`p50`, `p90`, `p99`, `max`) before locking `max_length`.
- [ ] Perform a **shuffled 3-way split** (`seed=42`):
  - Stage 1 (`1,000` rows): `800` train / `100` val / `100` test
  - Stage 2 (`15,000` rows): `12,000` train / `1,500` val / `1,500` test
- [ ] Format consistently using `Qwen`'s chat template (or fixed plain prompt template):
  - **System:** *"Convert the user's question into a single valid SQL query using only the given table schema. Output SQL only."*
  - **User:** `Schema:\n{context}\n\nQuestion: {question}`
  - **Assistant:** `{answer}`
- [ ] Save `data/train.jsonl`, `data/val.jsonl`, `data/test.jsonl`, and inspect 3 random rows manually.

### Phase 2 — Baseline Evaluation BEFORE Training (`src/eval.py`)
- [ ] **Never train blind.** Score the **untouched base model** (`Qwen/Qwen2.5-0.5B-Instruct`) on `data/test.jsonl` first.
- [ ] Compute **3 real metrics** (deterministic `do_sample=False`):
  1. **Valid SQL parse rate (%)** (`sqlparse` / SQLite `EXPLAIN` check)
  2. **Normalized exact match (%)** (lowercase, collapse whitespace, strip trailing `;` / markdown fences)
  3. **Token/column recall or execution match (%)** (run `CREATE TABLE` + `EXPLAIN QUERY PLAN` on in-memory `sqlite3` to verify referenced tables/columns actually exist!)
- [ ] Save baseline metrics + sample failures to `results/baseline_eval.json`.

### Phase 3 — QLoRA SFT Training (`src/train.py`)
- [ ] Load `Qwen/Qwen2.5-0.5B-Instruct` in **4-bit NF4** (`BitsAndBytesConfig`, `bnb_4bit_compute_dtype=torch.bfloat16`, `bnb_4bit_use_double_quant=True`).
- [ ] Call `prepare_model_for_kbit_training(model)` **before** attaching LoRA.
- [ ] **LoRA Config:**
  - Start: `r=16`, `lora_alpha=32`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`, `lora_dropout=0.05`, `bias="none"`.
  - Print trainable parameter `%` (confirm `~0.5%–1.5%`).
- [ ] **Completion-Only Loss Masking (CRITICAL):**
  - Mask **system + user prompt tokens AND `<pad>` tokens** with `-100` so the model ONLY learns to generate the SQL answer (not to memorize the user's question or schema!).
  - Use `TRL` `SFTTrainer` (completion-only mode) or a small explicit collator verified by printing decoded unmasked tokens for row 0!
- [ ] **RTX 3050 Safe Training Args:**
  - `per_device_train_batch_size=1`
  - `per_device_eval_batch_size=1` *(never leave at default `8` — that OOMs during eval!)*
  - `gradient_accumulation_steps=8` (effective batch size `8`)
  - `learning_rate=2e-4`, `lr_scheduler_type="cosine"`, `warmup_ratio=0.05`
  - `bf16=True` (use `fp16=True` if running on Colab/Kaggle T4)
  - `activation_checkpointing=True` (replaces deprecated `gradient_checkpointing=True` in `transformers` v5/v6)
  - `eval_strategy="steps"` (e.g., every `50` steps in Stage 1, every `250` steps in Stage 2) + `load_best_model_at_end=True`
  - `metric_for_best_model="eval_loss"`, `save_total_limit=2`
- [ ] Save best LoRA adapter + tokenizer to `outputs/sql-lora-v1/`.
- [ ] Watch live VRAM/temp via Waybar `󰢮` indicator or `nvtop` (stay below `~3.3 GiB`).

### Phase 4 — Post-Training Evaluation & Error Analysis (`src/eval.py`)
- [ ] Run the **exact same `eval.py`** on `Base + outputs/sql-lora-v1/` over `data/test.jsonl`.
- [ ] Compare side-by-side table:
  - `val/test eval_loss` & perplexity
  - **Valid SQL parse rate %** (Base vs LoRA)
  - **Normalized exact match %** (Base vs LoRA)
  - **SQLite schema-valid execution %** (Base vs LoRA)
- [ ] Categorize 20 real errors in `results/error_analysis.md`:
  - Wrong column name? Wrong table? Missing `GROUP BY` / `WHERE`? Hallucinated markdown fences? Truncated schema?
- [ ] **Run 1 controlled experiment (v2)** based on the actual error buckets (e.g., scale `1K -> 15K` rows, adjust `r=8 vs 16 vs 32`, add `gate_proj/up_proj/down_proj`, tune `lr`). Track every run in a small table inside `results/experiments.md`.

### Phase 5 — Interactive Demo & Packaging
- [ ] Build `src/infer.py`: accepts a `CREATE TABLE` schema + English question, prints clean SQL + checks syntax via `sqlite3`.
- [ ] *(Optional)* Merge LoRA weights (`model.merge_and_unload()`) and export to `.gguf` (`llama.cpp`) so you can run your fine-tuned SQL model inside **LM Studio** or a tiny FastAPI endpoint.
- [ ] Push clean code + `README.md` with **real before-vs-after benchmark numbers** (no fake claims, `.gitignore` keeping `data/` and `outputs/` out of Git).

---

## 6. Quality & Discipline Rules

1. **Smoke test first:** Never launch a 1-hour `15K`-row run before `1K`-row Stage 1 finishes and passes `eval.py`.
2. **Never touch `test.jsonl` during training or tuning** — pick best hyperparams using `val.jsonl`, report final numbers on `test.jsonl`.
3. **Verify completion masking** on row 0 before step 1 — print which tokens have `label != -100`.
4. **No blind copy-paste:** Be able to explain `load_in_4bit`, `r`/`lora_alpha`, `-100` label masking, `per_device_eval_batch_size=1`, and why `test` is separate from `val`.
5. **Portfolio reminder (be honest):** Keep an eye on finishing **`sales-assist-bravo` Step 6 (auth) + Step 8 (`tests/evals/`)** alongside or right after this project so you have *two* finished, evaluated systems rather than two 80%-done repos.

---

## 7. First 3 Decisions to Confirm Before Writing Code

1. **Track:** **Text-to-SQL (`b-mc2/sql-create-context`, `78K` rows)** — yes, or prefer **Support Ticket Triage (`Tobi-Bueck/customer-support-tickets`)**?
2. **Base model:** **`Qwen/Qwen2.5-0.5B-Instruct`** locally first (`1K` smoke test -> `10K–15K` real run)?
3. **Stage 3 (`78K` full run):** Local only, or export the same script to a free **Kaggle / Colab T4** notebook later?
