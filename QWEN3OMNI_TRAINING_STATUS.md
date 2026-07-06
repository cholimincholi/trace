# Qwen3-Omni Training Pipeline — Status

Last update: 2026-05-24 — code complete for **SFT**; **GRPO trainer needs additional refactor before launch**.

## What's been added

### Model side
- **`models/model_qwen3omni.py`** — loader for `Qwen3OmniMoeForConditionalGeneration`.
  - Strips `talker` + `code2wav` (no text-to-speech needed) → saves ~5–10GB.
  - Strips `thinker.visual` (vision encoder unused).
  - Freezes audio tower; LoRA on attention only (`q_proj`/`k_proj`/`v_proj`/`o_proj`),
    skipping the 128 MoE expert MLPs that would explode parameter count.
  - Gradient checkpointing on the thinker.
- **`models/model_wrapper_qwen3omni.py`** — `Qwen3OmniThinkerWrapper` exposing a
  Qwen2-Audio-compatible `forward(input_ids, input_features, attention_mask,
  feature_attention_mask, labels, ...)` and `generate(...)`. Ignores `n_chunks`
  (Qwen3-Omni's audio encoder handles long audio internally).
- **`models/__init__.py`** — `load_model` / `load_model_meta` now dispatch based
  on `config.arch` (or model path heuristic) — `qwen2audio` (existing) vs
  `qwen3omni` (new).

### Data side
- **`dataset_qwen3omni.py`** — `Qwen3OmniDataset`.
  - Loads audio at 16 kHz (matches Whisper feature extractor).
  - No manual 30-second chunking; full audio handed to the processor.
  - Builds chat text **manually** (not via `apply_chat_template`) — because the
    official Qwen3-Omni template strips `<think>...</think>` from the last
    assistant message when user content is multimodal. We need to keep
    `<think>` for SFT labels.
  - `collater()` produces `input_ids`, `attention_mask`, `input_features`,
    `feature_attention_mask`, `labels` (labels are masked everywhere except the
    assistant response tokens).

### Trainer side (SFT)
- **`train.py`** updated: arch-aware `_make_dataset` picks `Qwen2AudioDataset`
  or `Qwen3OmniDataset`. `Runner` calls already pass `n_chunks=None`-tolerant
  kwargs through the wrapper.

### Configs
- **`configs/sft_qwen3omni_paper_final.yaml`** — SFT cold-start config:
  - Data: `joint_paper_final_38k.json` (AMR 30k + Reasoning 10k).
  - LoRA r=32 on thinker attention; freeze audio_tower.
  - FSDP across 4 GPUs, `batch_size_train=2`, `max_epoch=1`.

## Smoke tests run
- `test_qwen3omni_train.py` — loads model + LoRA, runs a single SFT forward+backward on a real TREA sample. **PASS**: loss 1.13, 62.7 GB GPU mem.
- `test_qwen3omni_dataset.py` — same with `Qwen3OmniDataset` over `joint_paper_final_38k.json`. **PASS**: loss 1.88, 62.7 GB mem, 106 label tokens.

## GRPO trainer — building blocks ready, integration pending

**`grpo_trainer_qwen3omni.py`** is added with the Qwen3-Omni equivalents of:
- `_cast_lm_head_to_fp32` (targets `thinker.lm_head` under PEFT).
- `_generate_completions_q3` (uses `thinker.generate(input_ids, input_features,
  ..., num_return_sequences=G)`).
- `_get_per_token_logps_q3` (full-sequence `thinker.forward(...)` with the audio
  re-encoded — G× audio passes per logprob batch; acceptable).

**What still needs doing before GRPO can launch**:
The parent `GRPORunner.train_epoch` (in `grpo_trainer_audio.py`) inlines the
sequence "build prompt embeds → generate G → compute logprobs → loss". To plug
the Qwen3-Omni methods in, we need to either:
1. Refactor the parent so each step is a hook (`_grpo_loss_for_batch(samples)`),
   then have the subclass override that one hook. Cleanest.
2. Override `train_epoch` entirely in `GRPORunnerQwen3Omni`. ~150 lines copy +
   replace the three Qwen2-Audio-specific calls.

Either is straightforward; both deferred until SFT is validated.

## Suggested next step (per user's request, stopped before launch)

Choose one:
- **(A) Launch SFT cold-start now**: `torchrun --nproc_per_node=4 train.py --config-name sft_qwen3omni_paper_final` on 4 free GPUs. ~8–12 h estimate.
- **(B) Adapt GRPO trainer first**, then run SFT → GRPO end-to-end.
- **(C) Test SFT on a tiny subset (e.g. 200 samples)** to measure throughput +
  memory before committing to full 38k run.

## Notes / gotchas

- Qwen3-Omni's `forward()` is the top-level multi-modal wrapper; we always
  dispatch to `thinker.forward(...)` to avoid spawning the talker.
- Audio token count on the wire equals `feature_attention_mask.sum() / 2`
  (Whisper-stride logic). The processor expands the single `<|audio_pad|>`
  placeholder automatically — we no longer build the expansion manually.
- MoE router auxiliary loss (`router_aux_loss_coef=0.001`) is left to its
  default. If we want to suppress it during SFT (cheaper, fewer surprises),
  set `output_router_logits=False` in the wrapper.
