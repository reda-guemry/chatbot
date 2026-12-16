# Concepts Learned in This Project

This document summarizes the main concepts used in the SupportMind chatbot project.

## 1. Large Language Models (LLMs) & Transformers
- **LLM**: a neural network trained on large text corpora to model and generate language.
- **Transformer**: architecture based on self-attention; it processes tokens in parallel and scales well.
- **Causal LM (decoder-only)**: predicts the next token given previous tokens (used for chat/generation). Qwen2.5-Instruct is a causal/instruction-tuned model.
- **Tokens**: subword units produced by a tokenizer; models consume token IDs, not raw text.
- **Context window**: max number of tokens the model can consider at once.

## 2. Instruction / Chat Formatting
- Instruction-tuned chat models expect structured **messages** with roles (e.g. `system`, `user`, `assistant`).
- **Chat template** (`tokenizer.apply_chat_template`) converts messages into the exact prompt format the model was trained with.
- A clear **system prompt** constrains behavior (professional support assistant, no invented order info).

## 3. Dataset & Preprocessing
- **Raw data**: original dataset fields (e.g. Bitext `instruction`, `response`, category/intent metadata).
- **Preprocessing**: cleaning text and converting rows into a consistent training format.
- **Interim data**: intermediate formatted dataset saved for traceability/debugging.
- **Processed data**: final dataset ready for training/evaluation.
- **Train/validation split**: separates data for learning vs. evaluation (here 90/10, fixed seed for reproducibility).

## 4. Fine-Tuning
- **Fine-tuning**: adapting a pretrained model to a specific task/domain using task data.
- **Supervised Fine-Tuning (SFT)**: training on input-response examples (instruction -> answer).
- **Catastrophic forgetting**: full fine-tuning can overwrite useful general knowledge; parameter-efficient methods reduce this risk/cost.

## 5. LoRA (Low-Rank Adaptation)
- **LoRA** freezes the base model weights and trains small low-rank matrices injected into selected layers.
- Instead of updating a full weight matrix `W`, it learns a low-rank update `ΔW = A * B`.
- **Key hyperparameters**:
  - `r` (rank): size/capacity of adapter matrices (higher = more capacity/cost).
  - `lora_alpha`: scaling factor for the LoRA update.
  - `lora_dropout`: dropout on LoRA layers for regularization.
  - `target_modules`: which projection matrices to adapt (e.g. `q_proj`, `k_proj`, `v_proj`, `o_proj`, MLP projections).
- **Benefits**: far fewer trainable parameters, faster/cheaper training, easy to save/share small adapters.

## 6. QLoRA (Quantized LoRA)
- **QLoRA** = 4-bit quantized base model + LoRA adapters.
- The frozen base model is loaded in low precision (NF4 4-bit via BitsAndBytes) to reduce VRAM; LoRA adapters are trained on top.
- **Benefits**: enables fine-tuning larger models on limited GPU memory.
- **Trade-off**: quantization introduces small numerical approximations; quality is usually close to LoRA but depends on setup.

## 7. BitsAndBytes / Quantization
- **Quantization**: representing weights with fewer bits (e.g. 4-bit instead of 16/32-bit).
- **NF4 (NormalFloat4)**: 4-bit quantization type suited for normally distributed weights.
- **Double quantization**: quantizes quantization constants to save extra memory.
- **Compute dtype** (e.g. fp16/bf16): dtype used for computation while weights are stored quantized.

## 8. Hugging Face Ecosystem (used)
- **Transformers**: load models/tokenizers, generate text.
- **Datasets**: load/save/process datasets (`load_dataset`, `load_from_disk`, `save_to_disk`).
- **PEFT**: parameter-efficient fine-tuning (LoRA adapters).
- **TRL**: training utilities for LLMs (`SFTTrainer`, `SFTConfig`).
- **Hugging Face Hub**: store/share models/adapters; `push_to_hub` / `snapshot_download`.

## 9. Training Mechanics
- **Epoch**: one pass over the training dataset.
- **Batch size**: examples processed per step.
- **Gradient accumulation**: simulates a larger batch by accumulating gradients over multiple steps.
- **Learning rate**: step size for optimizer updates.
- **Optimizer** (AdamW / paged AdamW): updates parameters to minimize loss.
- **Train loss / validation loss**: measure fit on training data vs generalization on unseen validation data.
- **Overfitting**: train loss improves but validation loss degrades.
- **Checkpoints**: saved training state/model snapshots during training.

## 10. Evaluation
- **Automatic metrics**:
  - **BLEU**: n-gram precision overlap with reference (common in text generation; strict).
  - **ROUGE**: recall-oriented n-gram overlap (ROUGE-1/2/L).
  - **BERTScore**: semantic similarity using contextual embeddings (better at paraphrases).
- **Human evaluation**: human raters score relevance, accuracy, coherence, and quality.
- **Hallucination**: model generates plausible but incorrect/unsupported information (e.g., fake order IDs, fake refunds). Must be checked, especially in support use cases.
- **Latency/throughput/memory**: operational metrics for deployment quality.

## 11. Inference & Generation
- **Autoregressive generation**: model generates one token at a time.
- **Greedy decoding (`do_sample=False`)**: picks the most likely next token (deterministic, good for evaluation).
- **Sampling**: random generation controlled by temperature/top-p (more varied, less deterministic).
- **Max new tokens**: limits response length.

## 12. KV Cache
- During generation, attention uses keys/values for previous tokens.
- **KV cache** stores previously computed K/V tensors so they are reused instead of recomputed.
- This reduces compute per generated token and speeds up decoding.

## 13. PagedAttention (vLLM)
- Naive KV-cache allocation reserves contiguous memory per request and wastes space (fragmentation/reserved max length).
- **PagedAttention** stores KV cache in fixed-size blocks ("pages") that can be allocated non-contiguously.
- Improves memory efficiency and allows serving more concurrent requests.

## 14. Continuous Batching
- **Static batching** waits for the whole batch to finish.
- **Continuous (in-flight) batching** dynamically adds/removes requests at each decoding iteration.
- Improves GPU utilization, throughput, and average latency under load.

## 15. vLLM Serving
- **vLLM** is an inference engine optimized for LLM serving (PagedAttention + continuous batching + efficient kernels).
- Can be used via Python API (`LLM`, `SamplingParams`) or as an **OpenAI-compatible API server** (`/v1/chat/completions`).
- Good fit for connecting a Streamlit frontend to a deployed model.

## 16. Practical Engineering Concepts
- **Reproducibility**: fixed seeds, saved splits/interim data, saved configs.
- **Separation of concerns**: notebooks for experiments; `src/` for reusable logic; `tests/` for validation.
- **Config-driven paths**: central config avoids hardcoded paths scattered across code.
- **Memory hygiene**: `del` + `gc.collect()` + `torch.cuda.empty_cache()` to avoid OOM/RAM buildup when loading multiple models.
- **Safe secrets handling**: `.env` for tokens; never hardcode HF tokens.
