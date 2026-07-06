"""
Evaluate AMR (Audio Moment Retrieval) on val set.
Supports batched inference and multi-GPU parallelism.

Usage:
    # Single GPU, batch_size=16
    CUDA_VISIBLE_DEVICES=4 python eval_amr.py \
        --ckpt Tuned/sft_amr_naive/202605061043/checkpoint_0.pth \
        --output eval_results/amr/sft_naive.json

    # Multi-GPU (4 GPUs)
    CUDA_VISIBLE_DEVICES=4,5,6,7 python eval_amr.py \
        --ckpt Tuned/sft_amr_hard_think/202605061309/checkpoint_0.pth \
        --output eval_results/amr/sft_hard_think.json \
        --num_gpus 4 --batch_size 16
"""

import argparse, json, os, re, sys
import numpy as np
import soundfile as sf
import librosa
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from models.model import load_model

VAL_ANN    = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_Val/sft_val_amr_1500.json"
MODEL_PATH = "/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
SAMPLE_RATE = 16000
WINDOW_SEC  = 30

FORMAT_INSTRUCTION = (
    " First, describe the acoustic characteristics of the target sound in <think></think> tags. "
    "Then provide the answer in <answer>start to end</answer> format."
)


# ── Audio helpers ─────────────────────────────────────────────────────────────

def load_audio(path):
    audio, sr = sf.read(path)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    if len(audio.shape) == 2:
        audio = audio[:, 0]
    if len(audio) < SAMPLE_RATE:
        audio = np.concatenate((audio, np.zeros(SAMPLE_RATE - len(audio))))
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
    return (input_length - 2) // 2 + 1


def prepare_batch_inputs(processor, batch_chunks, batch_prompts, device):
    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer
    audio_token = processor.audio_token

    all_audio_chunks, n_chunks_list, chat_texts = [], [], []

    for chunks, prompt_text in zip(batch_chunks, batch_prompts):
        total_tokens = sum(compute_audio_tokens(feature_extractor, c) for c in chunks)
        all_audio_chunks.extend(chunks)
        n_chunks_list.append(len(chunks))
        expanded_audio = audio_token * total_tokens
        chat_texts.append(
            f"<|im_start|>system\nYou are an audio analysis expert.<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Audio 1: <|audio_bos|>{expanded_audio}<|audio_eos|>\n"
            f"{prompt_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    audio_inputs = feature_extractor(
        all_audio_chunks, sampling_rate=SAMPLE_RATE, return_tensors="pt",
        return_attention_mask=True, padding="max_length",
    )
    tokenizer.padding_side = "left"
    text_inputs = tokenizer(chat_texts, return_tensors="pt", padding=True)
    tokenizer.padding_side = "right"

    return {
        "input_ids":              text_inputs["input_ids"].to(device),
        "attention_mask":         text_inputs["attention_mask"].to(device),
        "input_features":         audio_inputs["input_features"].to(device),
        "feature_attention_mask": audio_inputs["attention_mask"].to(device),
        "n_chunks":               n_chunks_list,
    }


# ── Metrics ───────────────────────────────────────────────────────────────────

def parse_answer(text):
    def to_float(s):
        return float(s.rstrip('.'))
    m = re.search(r'<answer>\s*([\d.]+)\s*to\s*([\d.]+)\s*</answer>', text)
    if m:
        try: return to_float(m.group(1)), to_float(m.group(2))
        except ValueError: pass
    m = re.search(r'([\d.]+)\s*to\s*([\d.]+)', text)
    if m:
        try: return to_float(m.group(1)), to_float(m.group(2))
        except ValueError: pass
    m = re.search(r'(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*seconds?', text)
    if m:
        try: return to_float(m.group(1)), to_float(m.group(2))
        except ValueError: pass
    return None


def iou(pred, gt):
    ps, pe = pred
    gs, ge = gt
    inter = max(0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0.0


def compute_metrics(results):
    ious = [r["iou"] for r in results]
    metrics = {"mIoU": float(np.mean(ious)), "n": len(ious)}
    for t in [0.3, 0.5, 0.7]:
        metrics[f"R@{t}"] = float(np.mean([i >= t for i in ious]))
    for level in ["easy", "medium", "hard"]:
        sub = [ious[i] for i, r in enumerate(results)
               if r.get("difficulty", {}).get("level") == level]
        if sub:
            metrics[f"mIoU_{level}"] = float(np.mean(sub))
            for t in [0.3, 0.5, 0.7]:
                metrics[f"R@{t}_{level}"] = float(np.mean([i >= t for i in sub]))
    return metrics


def print_metrics(metrics):
    print(f"\n{'='*55}")
    print(f"AMR Results  (n={metrics['n']})")
    print(f"{'='*55}")
    print(f"  mIoU   : {metrics['mIoU']:.4f}")
    for t in [0.3, 0.5, 0.7]:
        print(f"  R@{t}   : {metrics[f'R@{t}']:.4f}")
    print()
    for level in ["easy", "medium", "hard"]:
        if f"mIoU_{level}" in metrics:
            print(f"  [{level:6s}] mIoU={metrics[f'mIoU_{level}']:.4f}  "
                  f"R@0.3={metrics[f'R@0.3_{level}']:.4f}  "
                  f"R@0.5={metrics[f'R@0.5_{level}']:.4f}  "
                  f"R@0.7={metrics[f'R@0.7_{level}']:.4f}")
    print(f"{'='*55}\n")


# ── Worker ────────────────────────────────────────────────────────────────────

def _worker(rank, args, all_samples, output_queue):
    device = torch.device(f"cuda:{rank}")
    config = {
        "model_path": MODEL_PATH,
        "lora": True,
        "lora_rank": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.1,
        "freeze_audio_tower": True,
        "freeze_projector": False,
        "ckpt": args.ckpt,
    }
    model, processor = load_model(config)
    model = model.to(device).eval()

    num_gpus = args.num_gpus
    per_gpu = (len(all_samples) + num_gpus - 1) // num_gpus
    shard = all_samples[rank * per_gpu : (rank + 1) * per_gpu]
    print(f"[GPU {rank}] {len(shard)} samples, bs={args.batch_size}")

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    results = []
    n_batches = (len(shard) + args.batch_size - 1) // args.batch_size

    for bi in tqdm(range(n_batches), desc=f"GPU {rank}", position=rank, leave=True):
        batch = shard[bi * args.batch_size : (bi + 1) * args.batch_size]

        batch_chunks, batch_prompts, batch_meta = [], [], []
        for s in batch:
            if not os.path.exists(s["path"]):
                continue
            gt = parse_answer(s["text"])
            if gt is None:
                continue
            try:
                wav = load_audio(s["path"])
            except Exception:
                continue
            batch_chunks.append(chunk_audio(wav))
            batch_prompts.append(s["Q"])
            batch_meta.append((s, gt))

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
            output_texts = processor.tokenizer.batch_decode(
                generated_ids[:, input_len:], skip_special_tokens=True
            )
            for (s, gt), out in zip(batch_meta, output_texts):
                pred = parse_answer(out)
                results.append({
                    "recipe_id":  s.get("recipe_id", ""),
                    "Q":          s["Q"],
                    "gt":         list(gt),
                    "pred":       list(pred) if pred else None,
                    "raw_output": out,
                    "difficulty": s.get("difficulty", {}),
                    "iou":        iou(pred, gt) if pred else 0.0,
                })
        except torch.cuda.OutOfMemoryError:
            print(f"[GPU {rank}] OOM at batch {bi}, skipping")
            torch.cuda.empty_cache()

    output_queue.put(results)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",           default=None)
    parser.add_argument("--output",         required=True)
    parser.add_argument("--val_ann",        default=VAL_ANN)
    parser.add_argument("--batch_size",     type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--model_path",     default=MODEL_PATH,
                        help="Override base model path (e.g., merged SFT model for GRPO eval)")
    parser.add_argument("--think",          action="store_true",
                        help="Append format instruction for <think>+<answer> output")
    parser.add_argument("--explicit_task",  action="store_true",
                        help="Wrap Q with [Task: Audio Moment Retrieval] prefix + span instruction (matches explicit-task SFT)")
    parser.add_argument("--no_lora",        action="store_true",
                        help="Skip LoRA wrap (use merged HF base directly)")
    parser.add_argument("--num_gpus",       type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "model_path": args.model_path,
        "lora": not args.no_lora, "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
        "freeze_audio_tower": True, "freeze_projector": False,
        "ckpt": args.ckpt,
    }
    print(f"Loading model: {args.ckpt}")
    model, processor = load_model(config)
    model = model.to(device).eval()

    _raw = json.load(open(args.val_ann))
    ann = _raw["annotation"] if isinstance(_raw, dict) and "annotation" in _raw else _raw
    print(f"Val samples: {len(ann)}, batch_size: {args.batch_size}")

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    results = []
    n_batches = (len(ann) + args.batch_size - 1) // args.batch_size

    for bi in tqdm(range(n_batches), desc="AMR eval"):
        batch = ann[bi * args.batch_size : (bi + 1) * args.batch_size]
        batch_chunks, batch_prompts, batch_meta = [], [], []

        for s in batch:
            if not os.path.exists(s["path"]):
                continue
            gt = parse_answer(s["text"])
            if gt is None:
                continue
            try:
                wav = load_audio(s["path"])
            except Exception:
                continue
            if args.explicit_task:
                prompt = (
                    "[Task: Audio Moment Retrieval]\n"
                    f"{s['Q']}\n"
                    "Output the time span in <answer>start to end</answer> in seconds."
                )
            else:
                prompt = s["Q"] + (FORMAT_INSTRUCTION if args.think else "")
            batch_chunks.append(chunk_audio(wav))
            batch_prompts.append(prompt)
            batch_meta.append((s, gt))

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
            output_texts = processor.tokenizer.batch_decode(
                generated_ids[:, input_len:], skip_special_tokens=True
            )
            for (s, gt), out in zip(batch_meta, output_texts):
                pred = parse_answer(out)
                results.append({
                    "recipe_id":  s.get("recipe_id", ""),
                    "Q":          s["Q"],
                    "gt":         list(gt),
                    "pred":       list(pred) if pred else None,
                    "raw_output": out,
                    "difficulty": s.get("difficulty", {}),
                    "iou":        iou(pred, gt) if pred else 0.0,
                })
        except torch.cuda.OutOfMemoryError:
            print(f"OOM at batch {bi}, skipping")
            torch.cuda.empty_cache()

    metrics = compute_metrics(results)
    print_metrics(metrics)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
