#!/usr/bin/env python3
"""
RFT Data Filtering Pipeline (Time-R1 style)

Pipeline:
  1. Load SFT checkpoint → run inference on full candidate grounding data
  2. Compute IoU for each sample (predicted vs GT)
  3. Gaussian sample ~2.5K from IoU distribution (centered at 0.3, σ=0.2)
  4. Save filtered dataset for GRPO training

Usage:
  # Full pipeline (inference + filtering)
  python filter_rft_data.py \
      --candidate /path/to/coldstart_cot_grounding.json \
      --ckpt ./Tuned/sft_cot/202603171913/checkpoint_2.pth \
      --output-dir ./rft_filtering \
      --num-samples 2500

  # Filtering only (skip inference, use cached predictions)
  python filter_rft_data.py \
      --candidate /path/to/coldstart_cot_grounding.json \
      --cached-pred ./rft_filtering/predictions.json \
      --output-dir ./rft_filtering \
      --num-samples 2500
"""

import argparse
import json
import logging
import os
import re
import random
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ============================================================
# IoU Computation
# ============================================================

def compute_iou(pred, gt):
    """Compute IoU between two [start, end] segments."""
    if not pred or not gt:
        return 0.0
    intersection = max(0, min(pred[1], gt[1]) - max(pred[0], gt[0]))
    union = max(pred[1], gt[1]) - min(pred[0], gt[0])
    return intersection / union if union > 0 else 0.0


def parse_timestamp_from_text(text):
    """Parse timestamp(s) from model output or GT text.
    Returns list of (start, end) tuples (multi-span for repeat mode).
    Single-span callers can use result[0] if len==1.
    Handles: <answer>X to Y</answer>, <answer>X to Y, A to B</answer>, 'X to Y'
    """
    if not text or not text.strip():
        return []

    # Try <answer> tags first
    answer_matches = re.findall(r'<answer>(.*?)</answer>', text, re.DOTALL)
    search_text = answer_matches[-1].strip() if answer_matches else text.strip()

    # Parse all "X.X to Y.Y" or "X.X - Y.Y" patterns (handles multi-span)
    matches = re.findall(r'(\d+\.?\d*)\s*(?:to|and|-|–)\s*(\d+\.?\d*)', search_text, re.IGNORECASE)
    spans = []
    for m in matches:
        s, e = float(m[0]), float(m[1])
        if s > e:
            s, e = e, s
        spans.append((s, e))
    return spans


def parse_single_timestamp(text):
    """Backward-compat wrapper — returns first span or None."""
    spans = parse_timestamp_from_text(text)
    return spans[0] if spans else None


def compute_iou_multi(pred_span, gt_spans):
    """Compute max IoU between a single pred span and a list of GT spans."""
    if not pred_span or not gt_spans:
        return 0.0
    return max(compute_iou(pred_span, gt) for gt in gt_spans)


# ============================================================
# Step 1: Inference with SFT Model
# ============================================================

def _worker_inference(rank, num_gpus, candidate_path, ckpt_path, model_path,
                      batch_size, output_dir):
    """Worker: load model on assigned GPU, run inference on data shard, save to file."""
    from dataset_grpo import GRPODataset
    from models import load_model
    from omegaconf import OmegaConf

    device = torch.device(f"cuda:{rank}")
    logging.info(f"[GPU {rank}] Loading model...")

    model_config = OmegaConf.create({
        "model_path": model_path,
        "ckpt": ckpt_path,
        "lora": True,
        "lora_rank": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.1,
        "max_txt_len": 512,
    })

    model, processor = load_model(model_config)
    model.to(device).eval()

    dataset = GRPODataset(candidate_path, processor, max_audio_len=30, window_size=30)

    # Shard dataset across GPUs
    total = len(dataset)
    per_gpu = (total + num_gpus - 1) // num_gpus
    start_idx = rank * per_gpu
    end_idx = min(start_idx + per_gpu, total)
    indices = list(range(start_idx, end_idx))
    shard = Subset(dataset, indices)

    logging.info(f"[GPU {rank}] Samples {start_idx}-{end_idx} ({len(shard)} samples), bs={batch_size}")

    dataloader = DataLoader(
        shard,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=dataset.collater,
        pin_memory=True,
    )

    predictions = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"GPU {rank}", position=rank, leave=True):
            gpu_batch = {}
            for k, v in batch.items():
                if torch.is_tensor(v):
                    gpu_batch[k] = v.to(device)
                else:
                    gpu_batch[k] = v

            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    generated_ids = model.generate(
                        input_ids=gpu_batch["input_ids"],
                        attention_mask=gpu_batch["attention_mask"],
                        input_features=gpu_batch["input_features"],
                        feature_attention_mask=gpu_batch["feature_attention_mask"],
                        n_chunks=gpu_batch.get("n_chunks", None),
                        max_new_tokens=200,
                        num_beams=1,
                        do_sample=False,
                    )

                input_len = gpu_batch["input_ids"].shape[1]
                generated_ids = generated_ids[:, input_len:]
                texts = processor.batch_decode(generated_ids, skip_special_tokens=True)

                bs = len(batch["id"])
                for i in range(bs):
                    predictions.append({
                        "id": batch["id"][i],
                        "sample_index": batch["sample_index"][i],
                        "recipe_id": batch["recipe_id"][i],
                        "ground_truth": batch["text_answers"][i],
                        "solution": batch["solution"][i],
                        "duration": batch["duration"][i],
                        "prediction": texts[i],
                    })

            except torch.cuda.OutOfMemoryError:
                logging.warning(f"[GPU {rank}] OOM, skipping batch")
                torch.cuda.empty_cache()
                continue

    # Save shard predictions to file
    shard_path = os.path.join(output_dir, f"predictions_rank{rank}.json")
    with open(shard_path, "w") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    logging.info(f"[GPU {rank}] Saved {len(predictions)} predictions to {shard_path}")

    del model
    torch.cuda.empty_cache()


def run_inference(candidate_path, ckpt_path, model_path, output_dir,
                  batch_size=2, num_gpus=None):
    """Run SFT model inference parallelized across multiple GPUs."""

    if num_gpus is None:
        num_gpus = torch.cuda.device_count()
    num_gpus = min(num_gpus, torch.cuda.device_count())

    logging.info(f"Multi-GPU inference: {num_gpus} GPUs, batch_size={batch_size}/GPU")

    if num_gpus == 1:
        _worker_inference(0, 1, candidate_path, ckpt_path, model_path,
                          batch_size, output_dir)
    else:
        mp.spawn(
            _worker_inference,
            args=(num_gpus, candidate_path, ckpt_path, model_path,
                  batch_size, output_dir),
            nprocs=num_gpus,
            join=True,
        )

    # Merge shard results in order
    predictions = []
    for rank in range(num_gpus):
        shard_path = os.path.join(output_dir, f"predictions_rank{rank}.json")
        with open(shard_path) as f:
            predictions.extend(json.load(f))
        os.remove(shard_path)

    pred_path = os.path.join(output_dir, "predictions.json")
    with open(pred_path, "w") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    logging.info(f"Saved {len(predictions)} total predictions to {pred_path}")

    return predictions


# ============================================================
# Step 2: Compute IoU for each sample
# ============================================================

def compute_all_ious(predictions):
    """Compute IoU for each prediction against its ground truth."""
    results = []
    parse_ok = 0
    parse_fail = 0

    for pred in predictions:
        # Parse GT spans (supports multi-span for repeat mode)
        gt_text = pred.get("ground_truth", "")
        gt_spans = parse_timestamp_from_text(gt_text)

        # Fallback: try solution field
        if not gt_spans:
            sol = pred.get("solution", None)
            if isinstance(sol, dict):
                ts = sol.get("timestamps", [])
                if ts:
                    try:
                        gt_spans = [(float(ts[0][0]), float(ts[0][1]))]
                    except (ValueError, TypeError, IndexError):
                        pass
            elif isinstance(sol, list) and len(sol) == 2:
                try:
                    gt_spans = [(float(sol[0]), float(sol[1]))]
                except (ValueError, TypeError):
                    pass

        pred_text = pred["prediction"]
        pred_spans = parse_timestamp_from_text(pred_text)
        parsed = pred_spans[0] if pred_spans else None

        if gt_spans and parsed:
            iou = compute_iou_multi(parsed, gt_spans)
            parse_ok += 1
        else:
            iou = 0.0
            if not parsed:
                parse_fail += 1

        results.append({
            **pred,
            "parsed_pred": list(parsed) if parsed else None,
            "iou": round(iou, 4),
        })

    logging.info(f"IoU computed: {len(results)} samples")
    logging.info(f"  Parse OK: {parse_ok}, Parse fail: {parse_fail}")

    ious = [r["iou"] for r in results]
    logging.info(f"  Mean IoU: {np.mean(ious):.3f}, Median: {np.median(ious):.3f}")

    # Print distribution
    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    hist, _ = np.histogram(ious, bins=bins)
    logging.info("  IoU distribution:")
    for i in range(len(hist)):
        bar = "#" * (hist[i] // 20)
        logging.info(f"    [{bins[i]:.1f}, {bins[i+1]:.1f}): {hist[i]:5d}  {bar}")

    return results


# ============================================================
# Step 3: Gaussian Filtering
# ============================================================

def gaussian_filter(results, num_samples=2500, center=0.3, sigma=0.2, seed=42):
    """
    Sample from results using Gaussian distribution over IoU axis.
    Samples with IoU near `center` have highest probability.

    Time-R1 paper: Gaussian centered at 0.3, resulting in 2.5K samples.
    """
    rng = np.random.RandomState(seed)

    ious = np.array([r["iou"] for r in results])

    # Compute Gaussian probability for each sample based on its IoU
    probs = np.exp(-0.5 * ((ious - center) / sigma) ** 2)
    probs = probs / probs.sum()  # normalize to probability distribution

    # Sample without replacement
    n_available = len(results)
    n_select = min(num_samples, n_available)

    selected_indices = rng.choice(
        n_available, size=n_select, replace=False, p=probs
    )
    selected_indices = sorted(selected_indices)

    selected = [results[i] for i in selected_indices]

    # Log statistics
    selected_ious = [s["iou"] for s in selected]
    logging.info(f"Gaussian filtering: {n_available} -> {n_select} samples")
    logging.info(f"  Center={center}, Sigma={sigma}")
    logging.info(f"  Selected IoU mean: {np.mean(selected_ious):.3f}, "
                 f"median: {np.median(selected_ious):.3f}, "
                 f"std: {np.std(selected_ious):.3f}")

    # Print selected distribution
    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    hist, _ = np.histogram(selected_ious, bins=bins)
    logging.info("  Selected IoU distribution:")
    for i in range(len(hist)):
        bar = "#" * (hist[i] // 5)
        logging.info(f"    [{bins[i]:.1f}, {bins[i+1]:.1f}): {hist[i]:5d}  {bar}")

    return selected


# ============================================================
# Step 4: Build GRPO training dataset
# ============================================================

def build_grpo_dataset(selected, candidate_path, output_path):
    """Build the final GRPO training JSON from selected samples."""
    # Load original annotations to get full metadata
    with open(candidate_path) as f:
        orig_data = json.load(f)
    orig_anns = orig_data["annotation"]

    # Index by recipe_id for fast lookup
    orig_lookup = {a["recipe_id"]: a for a in orig_anns}

    grpo_anns = []
    for s in selected:
        recipe_id = s["recipe_id"]
        orig = orig_lookup.get(recipe_id)
        if orig is None:
            logging.warning(f"recipe_id {recipe_id} not found in original data, using prediction metadata")
            ann = {
                "recipe_id": recipe_id,
                "task": "grounding",
                "is_negative": False,
                "path": s["id"],
                "total_duration": s["duration"],
                "Q": "",
                "text": s["ground_truth"],
                "iou": s["iou"],
            }
        else:
            ann = {**orig, "iou": s["iou"]}
        grpo_anns.append(ann)

    output = {"annotation": grpo_anns}
    with open(output_path, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    logging.info(f"Saved GRPO dataset: {output_path} ({len(grpo_anns)} samples)")

    return output


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="RFT Data Filtering Pipeline")
    parser.add_argument("--candidate", type=str, required=True,
                        help="Full candidate grounding dataset (JSON)")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="SFT checkpoint path (skip if --cached-pred is given)")
    parser.add_argument("--model-path", type=str,
                        default="/mnt/storage/avqa/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a",
                        help="Base model path")
    parser.add_argument("--cached-pred", type=str, default=None,
                        help="Cached predictions JSON (skip inference)")
    parser.add_argument("--output-dir", type=str, default="./rft_filtering",
                        help="Output directory")
    parser.add_argument("--num-samples", type=int, default=2500,
                        help="Number of samples to select")
    parser.add_argument("--gaussian-center", type=float, default=0.3,
                        help="Gaussian center on IoU axis")
    parser.add_argument("--gaussian-sigma", type=float, default=0.2,
                        help="Gaussian sigma")
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Inference batch size (per GPU)")
    parser.add_argument("--num-gpus", type=int, default=None,
                        help="Number of GPUs for parallel inference (default: all available)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Step 1: Get predictions
    if args.cached_pred:
        logging.info(f"Loading cached predictions from {args.cached_pred}")
        with open(args.cached_pred) as f:
            predictions = json.load(f)
        logging.info(f"Loaded {len(predictions)} predictions")
    else:
        if not args.ckpt:
            parser.error("--ckpt is required when --cached-pred is not given")
        predictions = run_inference(
            args.candidate, args.ckpt, args.model_path,
            args.output_dir, batch_size=args.batch_size,
            num_gpus=args.num_gpus,
        )

    # Step 2: Compute IoU
    logging.info("=" * 60)
    logging.info("Step 2: Computing IoU for all samples")
    logging.info("=" * 60)
    results = compute_all_ious(predictions)

    results_path = os.path.join(args.output_dir, "results_with_iou.json")
    with open(results_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logging.info(f"Saved results with IoU to {results_path}")

    # Step 3: Gaussian filtering
    logging.info("=" * 60)
    logging.info("Step 3: Gaussian filtering")
    logging.info("=" * 60)
    selected = gaussian_filter(
        results,
        num_samples=args.num_samples,
        center=args.gaussian_center,
        sigma=args.gaussian_sigma,
        seed=args.seed,
    )

    # Step 4: Build GRPO dataset
    logging.info("=" * 60)
    logging.info("Step 4: Building GRPO training dataset")
    logging.info("=" * 60)
    output_path = os.path.join(
        args.output_dir,
        f"grpo_gaussian_c{args.gaussian_center}_s{args.gaussian_sigma}_{args.num_samples}.json"
    )
    build_grpo_dataset(selected, args.candidate, output_path)

    logging.info("=" * 60)
    logging.info("Done! Next steps:")
    logging.info(f"  1. Update grpo_config.yaml train_ann_path to: {output_path}")
    logging.info(f"  2. Run GRPO training: python grpo_audio.py --config-name grpo_config")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
