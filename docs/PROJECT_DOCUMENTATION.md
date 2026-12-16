# SupportMind — Project Documentation

## 1. Project Overview
SupportMind is a customer-support chatbot project built around the **Qwen/Qwen2.5-1.5B-Instruct** causal language model.  
The goal is to fine-tune an instruction model for e-commerce customer support, evaluate it, optimize inference, and expose it through an API/app.

**Task domain:** e-commerce customer support (tracking, returns, payment issues, account/help requests, etc.)  
**Dataset:** `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (Bitext).

## 2. What Was Done (Pipeline)
1. **Setup & EDA (Notebook 00)**
   - Loaded the Bitext dataset.
   - Inspected structure, columns, examples, category/intent distribution, and text lengths.
   - Saved raw dataset locally to `data/raw/`.

2. **Preprocessing (Notebook 01)**
   - Formatted raw rows into chat messages (`system`, `user`, `assistant`).
   - Saved **interim** formatted data to `data/interim/`.
   - Created and saved a reproducible **train/validation split** to `data/splits/` (`test_size=0.1`, `seed=42`).
   - Saved the full processed dataset to `data/processed/`.

3. **Base model inspection (Notebook 02)**
   - Loaded `Qwen/Qwen2.5-1.5B-Instruct` with Hugging Face Transformers.
   - Inspected model config (layers, hidden size, heads, vocab).
   - Saved a local base model copy to `models/base/`.

4. **LoRA fine-tuning (Notebook 03)**
   - Loaded processed data and applied chat template (`tokenizer.apply_chat_template`).
   - Fine-tuned with PEFT LoRA + TRL `SFTTrainer` (10 epochs).
   - Logged train/validation loss.
   - Saved LoRA adapters locally to `models/lora/adapters/` (checkpoints in `models/lora/checkpoints/`).
   - Optional push to Hugging Face Hub (env-driven).

5. **QLoRA fine-tuning (Notebook 04)**
   - Loaded base model in 4-bit (BitsAndBytes NF4) + LoRA.
   - Trained with same supervised setup (10 epochs).
   - Tracked memory/VRAM usage.
   - Saved QLoRA adapters to `models/qlora/adapters/`.
   - Optional push to Hugging Face Hub.

6. **Evaluation (Notebook 05)**
   - Compared **Base vs LoRA vs QLoRA** on the same eval prompts.
   - Automatic metrics: BLEU, ROUGE, BERTScore.
   - Training analysis: train/validation loss and runtime from `trainer_state.json`.
   - Human evaluation template CSV (`reports/human_evaluation_template.csv`).
   - Simple hallucination-flag heuristic.

7. **vLLM optimization & API (Notebook 06)**
   - Explained PagedAttention, KV cache, continuous batching.
   - Prepared merged final model for serving.
   - Showed vLLM Python API and OpenAI-compatible server config.
   - Benchmark plan: Transformers vs vLLM (latency, TTFT, throughput, memory).

8. **Source code (`src/`)**
   - Reusable, testable modules for preprocessing, prompts, inference, evaluation, config, and model selection.
   - Unit tests for pure logic (no training/GPU required).

## 3. Repository Structure
```text
.
├── configs/                 # Project config (TOML)
├── data/
│   ├── raw/                 # Original downloaded dataset
│   ├── interim/             # Formatted intermediate dataset
│   ├── splits/              # Train/validation split
│   └── processed/           # Final processed dataset used by training/eval
├── docs/                    # Project & concept documentation
├── models/
│   ├── base/                # Local base model copy
│   ├── lora/adapters/       # LoRA adapters (chosen candidates)
│   ├── qlora/adapters/      # QLoRA adapters (chosen candidates)
│   ├── final/               # THE chosen model for deployment/app
│   └── merged_final/        # Merged standalone model for vLLM
├── notebooks/               # 00..06 step-by-step notebooks
├── scripts/                 # Utility scripts (HF download, etc.)
├── src/chatbot/             # Reusable package code
└── tests/                   # Unit tests
```

## 4. Model Policy (important)
- Keep training artifacts (`lora/`, `qlora/`) for comparison.
- **Choose one final model** after evaluation and export/copy it to `models/final/` (or `models/merged_final/` for vLLM).
- The app/inference code should point to the **chosen** model (`models/final` / merged model), not load all models.

## 5. Configuration
Configuration lives in `configs/config.toml` and is loaded by `src/chatbot/config.py` (with safe defaults).
Main settings:
- base model name
- data/model paths
- system prompt
- max new tokens
- seed / test split size

## 6. Running (local/cloud)
```bash
uv sync --extra eval --extra viz
uv run jupyter lab
```
Run notebooks in order: `00 -> 01 -> 02 -> 03 -> 04 -> 05 -> 06`.

For model download from HF (adapters + trainer_state):
```bash
uv run python scripts/download_models_from_hf.py
```

## 7. Tests
```bash
uv run pytest -q
```
Tests cover pure logic (preprocessing, prompt formatting, metrics, config/model selection). They do not run training or load large models.
