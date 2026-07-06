"""
Evaluate Qwen2Audio (SFT or GRPO checkpoint) on MMAU mini-test.

Usage:
  python eval_mmau.py --config configs/mmau/mmau_sft_5k.yaml
  python eval_mmau.py --config configs/mmau/mmau_grpo_15k.yaml --task sound
"""

import argparse
import json
import logging
import os
import re
import sys

import numpy as np
import soundfile as sf
import librosa
import torch
import torch.multiprocessing as mp
import yaml
from tqdm import tqdm

# Add parent paths for model imports
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Qwen2Audio"))

from models.model import load_model
from dataset import FORMAT_INSTRUCTION

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

TASKS = ["sound", "music", "speech"]
SAMPLE_RATE = 16000
WINDOW_SEC = 30


# ── Audio helpers (same logic as dataset.py) ────────────────────────

def load_audio(path):
    """Load audio, resample to 16kHz mono."""
    audio, sr = sf.read(path)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    if len(audio.shape) == 2:
        audio = audio[:, 0]
    if len(audio) < SAMPLE_RATE:
        audio = np.concatenate((audio, np.zeros(SAMPLE_RATE - len(audio))), axis=0)
    return audio.astype(np.float32)


def chunk_audio(wav):
    """Split audio into WINDOW_SEC chunks (same as dataset.py)."""
    chunk_size = SAMPLE_RATE * WINDOW_SEC
    n_chunks = max(1, (len(wav) + chunk_size - 1) // chunk_size)
    chunks = []
    for i in range(n_chunks):
        chunk = wav[i * chunk_size : (i + 1) * chunk_size]
        if len(chunk) < SAMPLE_RATE:
            chunk = np.concatenate((chunk, np.zeros(SAMPLE_RATE - len(chunk), dtype=np.float32)))
        chunks.append(chunk)
    return chunks


def compute_audio_tokens(feature_extractor, chunk):
    """Compute how many audio tokens a chunk produces (same as dataset.py)."""
    feat = feature_extractor(
        chunk, sampling_rate=SAMPLE_RATE, return_tensors="np",
        return_attention_mask=True, padding="max_length",
    )
    mel_len = int(feat["attention_mask"].sum())
    input_length = (mel_len - 1) // 2 + 1
    num_tokens = (input_length - 2) // 2 + 1
    return num_tokens


# ── MMAU official string_match (from github.com/Sakshi113/MMAU) ────

def string_match(answer, prediction, choices):
    """MMAU official matching: token-based inclusion check."""
    def tokenize(text):
        return set(re.findall(r'\b\w+\b', text.lower()))

    prediction_tokens = tokenize(prediction)
    answer_tokens = tokenize(answer)

    if not prediction_tokens:
        return False

    incorrect_tokens = set()
    for choice in choices:
        choice_tokens = tokenize(choice)
        if choice_tokens != answer_tokens:
            incorrect_tokens.update(choice_tokens - answer_tokens)

    cond1 = answer_tokens.issubset(prediction_tokens)
    cond2 = prediction_tokens.isdisjoint(incorrect_tokens)

    return cond1 and cond2


# ── Mode-specific prompt / parsing ─────────────────────────────────

def format_mcq_prompt(question, choices, mode):
    """Format MCQ question based on mode."""
    if isinstance(choices, str):
        choices = json.loads(choices)
    choices_str = "\n".join(f"({chr(65+i)}) {c}" for i, c in enumerate(choices))

    if mode == "r1aqa":
        # R1-AQA format: choices as list, no letter labels
        return (
            f"{question} "
            f"Please choose the answer from the following options: {choices}. "
            f"Output the thinking process in <think> </think> "
            f"and final answer in <answer> </answer>."
        )
    elif mode == "base":
        return (
            f"{question}\n\n"
            f"{choices_str}\n\n"
            f"Answer with the correct option letter only (A, B, C, or D)."
        )
    else:  # cot — uses FORMAT_INSTRUCTION from dataset.py + MCQ guidance
        return (
            f"{question}\n\n"
            f"{choices_str}\n"
            f"{FORMAT_INSTRUCTION} "
            f"Choose one of A, B, C, or D."
        )


def parse_answer_base(text, choices):
    """Parse answer for base mode: extract letter -> choice text."""
    if isinstance(choices, str):
        choices = json.loads(choices)
    text = text.strip()

    match = re.search(r"\(\s*([A-D])\s*\)|(?<![a-zA-Z])([A-D])(?:\s*[\)\.\:])", text)
    if match:
        letter = match.group(1) or match.group(2)
        idx = ord(letter) - ord("A")
        if 0 <= idx < len(choices):
            return choices[idx]

    for choice in choices:
        if choice.lower() in text.lower():
            return choice

    return text.strip()


def parse_answer_cot(text, choices):
    """Parse answer for CoT mode: extract from <answer> tag, fallback to letter/text."""
    if isinstance(choices, str):
        choices = json.loads(choices)
    text = text.strip()

    # 1) Try <answer> tag
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', text, re.DOTALL)
    if match:
        answer_text = match.group(1).strip()
        letter_match = re.match(r'^\(?([A-D])\)?\.?$', answer_text.strip())
        if letter_match:
            idx = ord(letter_match.group(1)) - ord("A")
            if 0 <= idx < len(choices):
                return choices[idx]
        # Check if answer text matches a choice
        for choice in choices:
            if choice.lower() in answer_text.lower():
                return choice
        return answer_text

    # 2) Fallback: try explicit letter pattern
    letter_match = re.search(r"\(\s*([A-D])\s*\)|(?<![a-zA-Z])([A-D])(?:\s*[\)\.\:])", text)
    if letter_match:
        letter = letter_match.group(1) or letter_match.group(2)
        idx = ord(letter) - ord("A")
        if 0 <= idx < len(choices):
            return choices[idx]

    # 3) Fallback: check if any choice text appears
    for choice in choices:
        if choice.lower() in text.lower():
            return choice

    return text.strip()


# ── Build model inputs (following dataset.py collater logic) ────────

def prepare_inputs(processor, chunks, prompt_text, device):
    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer
    audio_token = processor.audio_token

    total_tokens = 0
    for chunk in chunks:
        total_tokens += compute_audio_tokens(feature_extractor, chunk)

    audio_inputs = feature_extractor(
        chunks, sampling_rate=SAMPLE_RATE, return_tensors="pt",
        return_attention_mask=True, padding="max_length",
    )
    input_features = audio_inputs["input_features"]
    feature_attention_mask = audio_inputs["attention_mask"]

    expanded_audio = audio_token * total_tokens
    chat_text = (
        f"<|im_start|>system\nYou are an audio analysis expert.<|im_end|>\n"
        f"<|im_start|>user\n"
        f"Audio 1: <|audio_bos|>{expanded_audio}<|audio_eos|>\n"
        f"{prompt_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    text_inputs = tokenizer([chat_text], return_tensors="pt", padding=True)

    return {
        "input_ids": text_inputs["input_ids"].to(device),
        "attention_mask": text_inputs["attention_mask"].to(device),
        "input_features": input_features.to(device),
        "feature_attention_mask": feature_attention_mask.to(device),
        "n_chunks": [len(chunks)],
    }


def prepare_batch_inputs(processor, batch_chunks, batch_prompts, device):
    """Prepare batched inputs for multiple samples."""
    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer
    audio_token = processor.audio_token

    all_audio_chunks = []
    n_chunks_list = []
    chat_texts = []

    for chunks, prompt_text in zip(batch_chunks, batch_prompts):
        total_tokens = 0
        for chunk in chunks:
            total_tokens += compute_audio_tokens(feature_extractor, chunk)

        all_audio_chunks.extend(chunks)
        n_chunks_list.append(len(chunks))

        expanded_audio = audio_token * total_tokens
        chat_text = (
            f"<|im_start|>system\nYou are an audio analysis expert.<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Audio 1: <|audio_bos|>{expanded_audio}<|audio_eos|>\n"
            f"{prompt_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        chat_texts.append(chat_text)

    audio_inputs = feature_extractor(
        all_audio_chunks, sampling_rate=SAMPLE_RATE, return_tensors="pt",
        return_attention_mask=True, padding="max_length",
    )

    text_inputs = tokenizer(chat_texts, return_tensors="pt", padding=True)

    return {
        "input_ids": text_inputs["input_ids"].to(device),
        "attention_mask": text_inputs["attention_mask"].to(device),
        "input_features": audio_inputs["input_features"].to(device),
        "feature_attention_mask": audio_inputs["attention_mask"].to(device),
        "n_chunks": n_chunks_list,
    }


# ── Worker for multi-GPU inference ──────────────────────────────────

def _worker_evaluate(rank, num_gpus, all_samples, cfg, mode, gen_kwargs, output_dir, batch_size):
    """Worker: run batched inference on shard of samples on assigned GPU."""
    device = torch.device(f"cuda:{rank}")
    model_cfg = cfg["model"]
    config = {
        "model_path": model_cfg["model_path"],
        "lora": model_cfg.get("lora", False),
        "lora_rank": model_cfg.get("lora_rank", 32),
        "lora_alpha": model_cfg.get("lora_alpha", 64),
        "lora_dropout": model_cfg.get("lora_dropout", 0.0),
        "freeze_audio_tower": model_cfg.get("freeze_audio_tower", True),
        "freeze_projector": model_cfg.get("freeze_projector", False),
        "ckpt": model_cfg.get("ckpt"),
    }

    logger.info(f"[GPU {rank}] Loading model...")
    model, processor = load_model(config)
    model = model.to(device)
    model.eval()

    parse_fn = parse_answer_base if mode == "base" else parse_answer_cot
    mmau_base = cfg["mmau"]["mmau_base"]
    audio_dir = os.path.join(mmau_base, "audio")

    # Shard samples
    per_gpu = (len(all_samples) + num_gpus - 1) // num_gpus
    start = rank * per_gpu
    end = min(start + per_gpu, len(all_samples))
    shard = all_samples[start:end]
    logger.info(f"[GPU {rank}] Samples {start}-{end} ({len(shard)} samples), bs={batch_size}")

    predictions = []
    n_batches = (len(shard) + batch_size - 1) // batch_size

    for bi in tqdm(range(n_batches), desc=f"GPU {rank}", position=rank, leave=True):
        batch_samples = shard[bi * batch_size : (bi + 1) * batch_size]

        batch_chunks = []
        batch_prompts = []
        batch_meta = []
        for sample in batch_samples:
            audio_path = os.path.join(audio_dir, sample["audio_file"])
            if not os.path.exists(audio_path):
                continue
            choices = sample["choices"]
            choices_list = json.loads(choices) if isinstance(choices, str) else choices
            prompt_text = format_mcq_prompt(sample["question"], choices_list, mode)

            wav = load_audio(audio_path)
            chunks = chunk_audio(wav)
            batch_chunks.append(chunks)
            batch_prompts.append(prompt_text)
            batch_meta.append((sample, choices_list))

        if not batch_chunks:
            continue

        try:
            inputs = prepare_batch_inputs(processor, batch_chunks, batch_prompts, device)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                generated_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    input_features=inputs["input_features"],
                    feature_attention_mask=inputs["feature_attention_mask"],
                    n_chunks=inputs["n_chunks"],
                    **gen_kwargs,
                )

            input_len = inputs["input_ids"].shape[1]
            new_ids = generated_ids[:, input_len:]
            output_texts = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)

            for (sample, choices_list), output_text in zip(batch_meta, output_texts):
                pred_answer = parse_fn(output_text, choices_list)
                gt_answer = sample["answer"]
                subcat = sample.get("sub_category") or sample.get("sub-category", "unknown")
                predictions.append({
                    "id": sample["id"],
                    "task": sample["task"],
                    "sub_category": subcat,
                    "question": sample["question"],
                    "choices": choices_list,
                    "gt_answer": gt_answer,
                    "pred_answer": pred_answer,
                    "raw_output": output_text,
                    "correct_exact": pred_answer.strip().lower() == gt_answer.strip().lower(),
                    "correct_strmatch": string_match(gt_answer, pred_answer, choices_list),
                })
        except torch.cuda.OutOfMemoryError:
            logger.warning(f"[GPU {rank}] OOM at batch {bi}, falling back to bs=1")
            torch.cuda.empty_cache()
            for sample, choices_list in batch_meta:
                chunks_i = batch_chunks[batch_meta.index((sample, choices_list))]
                prompt_i = batch_prompts[batch_meta.index((sample, choices_list))]
                inputs = prepare_inputs(processor, chunks_i, prompt_i, device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    generated_ids = model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        input_features=inputs["input_features"],
                        feature_attention_mask=inputs["feature_attention_mask"],
                        n_chunks=inputs["n_chunks"],
                        **gen_kwargs,
                    )
                input_len = inputs["input_ids"].shape[1]
                new_ids = generated_ids[:, input_len:]
                output_text = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0]
                pred_answer = parse_fn(output_text, choices_list)
                gt_answer = sample["answer"]
                subcat = sample.get("sub_category") or sample.get("sub-category", "unknown")
                predictions.append({
                    "id": sample["id"],
                    "task": sample["task"],
                    "sub_category": subcat,
                    "question": sample["question"],
                    "choices": choices_list,
                    "gt_answer": gt_answer,
                    "pred_answer": pred_answer,
                    "raw_output": output_text,
                    "correct_exact": pred_answer.strip().lower() == gt_answer.strip().lower(),
                    "correct_strmatch": string_match(gt_answer, pred_answer, choices_list),
                })

    shard_path = os.path.join(output_dir, f"mmau_preds_rank{rank}.json")
    with open(shard_path, "w") as f:
        json.dump(predictions, f, ensure_ascii=False)
    logger.info(f"[GPU {rank}] Saved {len(predictions)} predictions")

    del model
    torch.cuda.empty_cache()


# ── Main evaluation ─────────────────────────────────────────────────

def evaluate(cfg, task_filter=None, num_gpus=None, batch_size=8):
    mmau_cfg = cfg["mmau"]
    run_cfg = cfg["run"]

    mode = mmau_cfg.get("mode", "cot")
    mmau_base = mmau_cfg["mmau_base"]
    save_pred = mmau_cfg.get("save_pred")

    gen_kwargs = {
        "max_new_tokens": run_cfg.get("max_new_tokens", 200),
        "num_beams": run_cfg.get("num_beams", 1),
        "do_sample": run_cfg.get("do_sample", False),
        "repetition_penalty": run_cfg.get("repetition_penalty", 1.0),
        "length_penalty": run_cfg.get("length_penalty", 1.0),
    }

    # Load metadata
    split = mmau_cfg.get("split", "test_mini")
    meta_path = os.path.join(mmau_base, f"{split}.json")
    logger.info(f"Loading metadata: {meta_path}")

    with open(meta_path) as f:
        all_samples = json.load(f)

    # Filter by task if specified
    if task_filter:
        all_samples = [s for s in all_samples if s["task"] == task_filter]

    logger.info(f"Total samples: {len(all_samples)}, mode: {mode}, batch_size: {batch_size}")
    logger.info(f"Generate: {gen_kwargs}")

    # Determine GPU count
    if num_gpus is None:
        num_gpus = torch.cuda.device_count()
    num_gpus = min(num_gpus, torch.cuda.device_count())

    # Output dir for shard results
    output_dir = os.path.dirname(save_pred) if save_pred else "."
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Running on {num_gpus} GPU(s), batch_size={batch_size}")

    if num_gpus == 1:
        _worker_evaluate(0, 1, all_samples, cfg, mode, gen_kwargs, output_dir, batch_size)
    else:
        mp.spawn(
            _worker_evaluate,
            args=(num_gpus, all_samples, cfg, mode, gen_kwargs, output_dir, batch_size),
            nprocs=num_gpus,
            join=True,
        )

    # Merge shard results
    all_predictions = []
    for rank in range(num_gpus):
        shard_path = os.path.join(output_dir, f"mmau_preds_rank{rank}.json")
        with open(shard_path) as f:
            all_predictions.extend(json.load(f))
        os.remove(shard_path)

    # Compute metrics
    all_results = {}
    for task in TASKS:
        task_preds = [p for p in all_predictions if p["task"] == task]
        if not task_preds:
            continue
        correct_exact = sum(1 for p in task_preds if p["correct_exact"])
        correct_strmatch = sum(1 for p in task_preds if p["correct_strmatch"])
        total = len(task_preds)
        all_results[task] = {
            "accuracy_exact": correct_exact / total * 100,
            "accuracy_strmatch": correct_strmatch / total * 100,
            "correct_exact": correct_exact,
            "correct_strmatch": correct_strmatch,
            "total": total,
        }

    total_exact = sum(r["correct_exact"] for r in all_results.values())
    total_strmatch = sum(r["correct_strmatch"] for r in all_results.values())
    total_samples = sum(r["total"] for r in all_results.values())
    overall_exact = total_exact / total_samples * 100 if total_samples > 0 else 0
    overall_strmatch = total_strmatch / total_samples * 100 if total_samples > 0 else 0

    logger.info(f"\n{'='*60}")
    logger.info(f"MMAU Overall ({mode} mode):")
    logger.info(f"  Exact match:  {total_exact}/{total_samples} = {overall_exact:.1f}%")
    logger.info(f"  String match: {total_strmatch}/{total_samples} = {overall_strmatch:.1f}%")
    for task, r in all_results.items():
        logger.info(f"  {task:<10}: exact={r['accuracy_exact']:.1f}%  strmatch={r['accuracy_strmatch']:.1f}%")
    logger.info(f"{'='*60}")

    if save_pred:
        with open(save_pred, "w", encoding="utf-8") as f:
            json.dump({
                "mode": mode,
                "config": cfg,
                "gen_kwargs": gen_kwargs,
                "results": all_results,
                "overall_exact": overall_exact,
                "overall_strmatch": overall_strmatch,
                "predictions": all_predictions,
            }, f, indent=2, ensure_ascii=False)
        logger.info(f"Predictions saved to {save_pred}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate on MMAU mini-test")
    parser.add_argument("--config", type=str, required=True, help="YAML config path")
    parser.add_argument("--task", type=str, default=None, choices=TASKS, help="Evaluate single task")
    parser.add_argument("--num-gpus", type=int, default=None, help="Number of GPUs (default: all)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size per GPU")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    evaluate(cfg, task_filter=args.task, num_gpus=args.num_gpus, batch_size=args.batch_size)
