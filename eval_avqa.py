"""
Evaluate Qwen2Audio on AVQA (MCQ) dataset.

Usage:
    python eval_avqa.py --config configs/mmau/mmau_sft_5k.yaml --save_pred eval_results/avqa/sft_5k.json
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
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from models.model import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WINDOW_SEC = 30


def load_audio(path):
    audio, sr = sf.read(path)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    if len(audio.shape) == 2:
        audio = audio[:, 0]
    if len(audio) < SAMPLE_RATE:
        audio = np.concatenate((audio, np.zeros(SAMPLE_RATE - len(audio))), axis=0)
    return audio.astype(np.float32)


def chunk_audio(wav):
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
    feat = feature_extractor(
        chunk, sampling_rate=SAMPLE_RATE, return_tensors="np",
        return_attention_mask=True, padding="max_length",
    )
    mel_len = int(feat["attention_mask"].sum())
    input_length = (mel_len - 1) // 2 + 1
    num_tokens = (input_length - 2) // 2 + 1
    return num_tokens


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


def format_mcq_prompt(question, choices):
    choices_str = "\n".join(f"({chr(65+i)}) {c}" for i, c in enumerate(choices))
    return (
        f"{question}\n\n"
        f"{choices_str}\n"
        f"Think step by step within <think> </think> tags. "
        f"Finally, give your answer in <answer> </answer> tags. "
        f"Choose one of A, B, C, or D."
    )


def parse_answer(text, choices):
    text = text.strip()

    # 1) Try <answer> tag
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', text, re.DOTALL)
    if match:
        answer_text = match.group(1).strip()
        letter_match = re.match(r'^\(?([A-D])\)?\.?$', answer_text.strip())
        if letter_match:
            idx = ord(letter_match.group(1)) - ord("A")
            if 0 <= idx < len(choices):
                return idx
        for i, choice in enumerate(choices):
            if choice.lower() in answer_text.lower():
                return i

    # 2) Fallback: letter pattern
    letter_match = re.search(r"\(\s*([A-D])\s*\)|(?<![a-zA-Z])([A-D])(?:\s*[\)\.\:])", text)
    if letter_match:
        letter = letter_match.group(1) or letter_match.group(2)
        return ord(letter) - ord("A")

    # 3) Fallback: choice text match
    for i, choice in enumerate(choices):
        if choice.lower() in text.lower():
            return i

    return -1


def evaluate(cfg, save_pred=None, start_idx=0, end_idx=None):
    model_cfg = cfg["model"]
    run_cfg = cfg.get("run", {})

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

    device = run_cfg.get("device", "cuda")
    gen_kwargs = {
        "max_new_tokens": run_cfg.get("max_new_tokens", 200),
        "num_beams": run_cfg.get("num_beams", 1),
        "do_sample": run_cfg.get("do_sample", False),
    }

    logger.info(f"Config: lora={config['lora']}, ckpt={config['ckpt']}")
    logger.info(f"Generate: {gen_kwargs}")

    model, processor = load_model(config)
    model = model.to(device)
    model.eval()

    # Load AVQA data
    avqa_dir = cfg.get("avqa", {}).get("data_dir", "/home/irteam/Qwen2Audio-GRPO/_DATASETS/AVQA_git")
    ann_path = os.path.join(avqa_dir, "train_r1aqa_line.json")

    data = []
    with open(ann_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    d = json.loads(line)
                    # audio_path: "./Joysw909/AVQA/VGG10000/xxx.wav" -> absolute path
                    ap = d["audio_path"]
                    # strip leading "./" and repo prefix
                    ap = ap.lstrip("./")
                    if ap.startswith("Joysw909/AVQA/"):
                        ap = ap[len("Joysw909/AVQA/"):]
                    d["audio_path"] = os.path.join(avqa_dir, ap)
                    data.append(d)
                except:
                    pass

    # Slice data for parallel processing
    if end_idx is None:
        end_idx = len(data)
    data = data[start_idx:end_idx]
    logger.info(f"Loaded {len(data)} AVQA samples (range [{start_idx}:{end_idx}])")

    correct = 0
    total = 0
    predictions = []

    for sample in tqdm(data, desc="AVQA"):
        audio_path = sample["audio_path"]
        if not os.path.exists(audio_path):
            continue

        choices = sample["multi_choice"]
        gt_idx = sample["answer"]
        prompt = format_mcq_prompt(sample["question_text"], choices)

        try:
            wav = load_audio(audio_path)
        except Exception as e:
            continue

        chunks = chunk_audio(wav)
        inputs = prepare_inputs(processor, chunks, prompt, device)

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

        pred_idx = parse_answer(output_text, choices)
        is_correct = pred_idx == gt_idx

        if is_correct:
            correct += 1
        total += 1

        predictions.append({
            "id": sample["id"],
            "question": sample["question_text"],
            "choices": choices,
            "gt_idx": gt_idx,
            "gt_answer": choices[gt_idx],
            "pred_idx": pred_idx,
            "pred_answer": choices[pred_idx] if 0 <= pred_idx < len(choices) else "PARSE_FAIL",
            "raw_output": output_text,
            "correct": is_correct,
            "question_type": sample.get("question_type", ""),
        })

    acc = correct / total * 100 if total > 0 else 0
    logger.info(f"\n{'='*50}")
    logger.info(f"AVQA Accuracy: {correct}/{total} = {acc:.1f}%")
    logger.info(f"{'='*50}")

    # Per question type
    from collections import Counter, defaultdict
    type_correct = defaultdict(int)
    type_total = defaultdict(int)
    for p in predictions:
        qt = p["question_type"]
        type_total[qt] += 1
        if p["correct"]:
            type_correct[qt] += 1

    logger.info("\nPer question type:")
    for qt in sorted(type_total.keys()):
        t = type_total[qt]
        c = type_correct[qt]
        logger.info(f"  {qt:<15}: {c}/{t} = {c/t*100:.1f}%")

    if save_pred:
        os.makedirs(os.path.dirname(save_pred), exist_ok=True)
        with open(save_pred, "w", encoding="utf-8") as f:
            json.dump({
                "accuracy": acc,
                "correct": correct,
                "total": total,
                "predictions": predictions,
            }, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved to {save_pred}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Model config YAML")
    parser.add_argument("--save_pred", default=None, help="Save predictions JSON")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    evaluate(cfg, save_pred=args.save_pred)
