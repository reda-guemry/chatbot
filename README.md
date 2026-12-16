# SupportMind — Customer Support Chatbot

SupportMind is a fine-tuned **Qwen/Qwen2.5-1.5B-Instruct** chatbot for e-commerce customer support.  
The project covers the full workflow: data analysis/preprocessing, LoRA/QLoRA fine-tuning, evaluation, and vLLM serving.

> **Status:** notebooks and reusable `src/` code are ready. Training/inference are intended to run on a CUDA machine (QLoRA/vLLM require Linux + CUDA).

---

## What this project does

- Uses the Bitext customer-support dataset to train a support assistant.
- Formats data into chat messages (`system`, `user`, `assistant`).
- Fine-tunes with **LoRA** and **QLoRA** (PEFT + TRL).
- Evaluates Base vs LoRA vs QLoRA (BLEU, ROUGE, BERTScore, loss/runtime, human eval template, hallucination flags).
- Prepares a **chosen final model** for deployment and serves it with **vLLM** (OpenAI-compatible API).

## Project structure

```text
.
├── configs/                         # Project config (TOML)
│   └── config.toml
├── data/
│   ├── raw/                         # Original dataset (saved by notebook 00)
│   ├── interim/                     # Intermediate formatted dataset (notebook 01)
│   ├── splits/                      # Train/validation split (notebook 01)
│   └── processed/                   # Final processed dataset for training/eval
├── docs/
│   ├── PROJECT_DOCUMENTATION.md     # Project pipeline and structure
│   └── CONCEPTS.md                  # Concepts learned (LoRA, QLoRA, vLLM, etc.)
├── models/
│   ├── base/                        # Local base model copy (notebook 02)
│   ├── lora/adapters/               # LoRA adapters
│   ├── qlora/adapters/              # QLoRA adapters
│   ├── final/                       # THE chosen model for the app (export/copy here)
│   └── merged_final/                # Merged standalone model for vLLM
├── notebooks/
│   ├── 00_setup_and_data_exploration.ipynb
│   ├── 01_dataset_preprocessing.ipynb
│   ├── 02_transformers_architecture.ipynb
│   ├── 03_lora_finetuning.ipynb
│   ├── 04_qlora_4bit.ipynb
│   ├── 04.5_download_models_from_hf.ipynb
│   ├── 05_evaluation.ipynb
│   └── 06_vllm_inference.ipynb
├── scripts/
│   └── download_models_from_hf.py
├── src/chatbot/                     # Reusable Python package
│   ├── config.py
│   ├── data/
│   ├── models/
│   ├── inference/
│   ├── evaluation/
│   └── training/
├── tests/                           # Unit tests (no training/GPU)
├── .env.example
└── pyproject.toml
```

## Requirements

- Python `>=3.11,<3.13`
- [`uv`](https://docs.astral.sh/uv/)
- For fine-tuning/serving with vLLM: **Linux + NVIDIA CUDA GPU**
- For local CPU-only work: you can edit code, run tests, and inspect notebooks (model loading/inference will be limited)

## Setup

### 1) Install `uv` (if needed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2) Install dependencies

From the project root:

```bash
uv sync
```

Useful extras:

```bash
# Evaluation metrics + plots (notebook 05)
uv sync --extra eval --extra viz

# vLLM serving (Linux + CUDA only)
uv sync --extra serve

# Streamlit app dependencies
uv sync --extra app
```

### 3) Configure environment variables

Create a local `.env` from the template:

```bash
cp .env.example .env
```

Fill in:

```env
HF_TOKEN=...
HF_LORA_REPO_ID=your-username/supportmind-qwen2.5-1.5b-lora
HF_QLORA_REPO_ID=your-username/supportmind-qwen2.5-1.5b-qlora
```

Notes:
- `HF_TOKEN` is required only to push/download private models.
- Never commit `.env`.

## Configuration

Project settings are centralized in `configs/config.toml` and loaded by `src/chatbot/config.py`.

It defines:
- base model name
- dataset name / processed dataset name
- data & model directories (`data/interim`, `data/splits`, `models/base`, `models/final`, ...)
- system prompt
- training defaults (`seed`, `test_size`)

## Notebook workflow (run in order)

Start Jupyter from the project environment:

```bash
uv run jupyter lab
```

Run notebooks from the `notebooks/` directory in this order:

1. `00_setup_and_data_exploration.ipynb` — EDA + save raw dataset
2. `01_dataset_preprocessing.ipynb` — format chat data, save interim + split + processed dataset
3. `02_transformers_architecture.ipynb` — load/inspect base model, save local copy to `models/base/`
4. `03_lora_finetuning.ipynb` — LoRA fine-tuning (saves adapters to `models/lora/`)
5. `04_qlora_4bit.ipynb` — QLoRA 4-bit fine-tuning (saves adapters to `models/qlora/`)
6. `04.5_download_models_from_hf.ipynb` — (optional) download adapters/trainer_state from Hugging Face
7. `05_evaluation.ipynb` — compare Base vs LoRA vs QLoRA
8. `06_vllm_inference.ipynb` — vLLM concepts, serving, and benchmark plan

### Data/model artifacts produced

- `data/raw/bitext_customer_support_llm_chatbot_training_dataset`
- `data/interim/bitext_customer_support_formatted`
- `data/splits/bitext_customer_support_split`
- `data/processed/bitext_customer_support_conversational`
- `models/base/` (base model copy)
- `models/lora/adapters/`, `models/lora/checkpoints/`
- `models/qlora/adapters/`, `models/qlora/checkpoints/`

## Model selection policy (important)

After evaluation, **choose one final model** for the application (do not use all models in production).

- Keep `models/lora/` and `models/qlora/` as training/evaluation artifacts.
- Export/copy the chosen model to:
  - `models/final/` (chosen adapter or chosen model for app), and/or
  - `models/merged_final/` (merged standalone model for vLLM)
- The code is designed to prefer `models/final/` when present.

## Download trained adapters from Hugging Face

If training was done on cloud, download adapters (and `trainer_state.json` when available) to the expected local paths:

```bash
uv run python scripts/download_models_from_hf.py
```

This places files where notebook 05 expects them:
- `models/lora/adapters/`
- `models/qlora/adapters/`
- `models/lora/checkpoints/checkpoint-hf/trainer_state.json` (if uploaded)
- `models/qlora/checkpoints/checkpoint-hf/trainer_state.json` (if uploaded)

## vLLM serving (Linux + CUDA)

Install serving dependency:

```bash
uv sync --extra serve
```

Merge the chosen adapter into a standalone model (see notebook 06), then start an OpenAI-compatible server:

```bash
uv run python -m vllm.entrypoints.openai.api_server \
  --model ./models/merged_final \
  --served-model-name supportmind-qwen \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 1024 \
  --dtype half
```

The API will expose endpoints such as:
- `GET /v1/models`
- `POST /v1/chat/completions`

## Source code (`src/chatbot`)

Reusable modules (separated by responsibility):

- `config.py` — loads `configs/config.toml`, exposes paths/constants
- `data/preprocess.py` — cleaning and chat formatting
- `models/prompts.py` — chat message/prompt helpers
- `models/loader.py` — final-model selection (prefers `models/final`)
- `inference/generate.py` — HF generation helper
- `inference/vllm_client.py` — OpenAI-compatible vLLM client payload/helpers
- `evaluation/metrics.py` — hallucination flags + trainer_state summary
- `training/utils.py` — memory cleanup helpers

## Tests

Run unit tests locally (no model download, no training):

```bash
uv run pytest -q
```

## Documentation

- `docs/PROJECT_DOCUMENTATION.md` — full project documentation (pipeline, structure, model policy)
- `docs/CONCEPTS.md` — concepts learned (Transformers, LoRA/QLoRA, quantization, metrics, KV cache, PagedAttention, continuous batching, vLLM)

## Notes / troubleshooting

- **`ModuleNotFoundError` in notebooks**: make sure Jupyter is launched with `uv run jupyter lab` and the kernel is the project `.venv`.
- **16 GB RAM local machine**: evaluation loads models one by one; notebooks include memory cleanup (`del` + `gc.collect()` + CUDA cache clear). Reduce `N_EVAL_SAMPLES` if needed.
- **QLoRA / vLLM**: require Linux + CUDA.
- **HF 403 on push**: check `HF_TOKEN` permissions and that `HF_*_REPO_ID` uses your real Hugging Face username (not `your-username/...`).
- **Secrets**: keep tokens in `.env` only.

## License

MIT (see `pyproject.toml`).
