"""
MMAU evaluation with R1-AQA prompt format.
Matches training prompt: choices as list, no letter labels, think+answer tags.

Usage:
  CUDA_VISIBLE_DEVICES=0,1,2 python eval_mmau_r1aqa.py \
      --checkpoint Tuned/swift_grpo_r1aqa_think/v6-20260414-120300/checkpoint-500 \
      --output eval_results/mmau_grpo_r1aqa_think
"""

import argparse
import json
import os
import re
import torch
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
import torch.multiprocessing as mp

SAMPLE_RATE = 16000


def load_audio(path):
    """Load audio matching training pipeline (dataset.py)."""
    audio, sr = sf.read(path)
    if len(audio.shape) == 2:
        audio = audio[:, 0]  # first channel, not mean
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    if len(audio) < SAMPLE_RATE:
        audio = np.concatenate((audio, np.zeros(SAMPLE_RATE - len(audio))), axis=0)
    return audio.astype(np.float32)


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


def parse_answer(response, choices):
    """Parse answer from model response."""
    # Try <answer> tag first
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', response, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fallback: check if any choice appears
    for choice in choices:
        if choice.lower() in response.lower():
            return choice
    return response.strip()


def worker(rank, args, samples):
    """Worker for single GPU inference."""
    device = f"cuda:{rank}"
    print(f"[GPU {rank}] Loading model... ({len(samples)} samples)")

    processor = AutoProcessor.from_pretrained(args.checkpoint)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, device_map=device
    )
    model.eval()

    audio_dir = os.path.join(args.mmau_dir, "audio")
    results = []

    for sample in tqdm(samples, desc=f"GPU {rank}", position=rank):
        audio_path = os.path.join(audio_dir, sample["audio_file"])
        if not os.path.exists(audio_path):
            continue

        question = sample["question"]
        choices = json.loads(sample["choices"]) if isinstance(sample["choices"], str) else sample["choices"]
        gt_answer = sample["answer"]

        # R1-AQA format prompt (matches training)
        choice_str = f"Please choose the answer from the following options: {choices}."
        prompt = f"{question} {choice_str} Output the thinking process in <think> </think> and final answer in <answer> </answer>."

        conversation = [
            {"role": "system", "content": "You are an audio analysis expert."},
            {"role": "user", "content": [
                {"type": "audio", "audio_url": audio_path},
                {"type": "text", "text": prompt},
            ]},
        ]

        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audio = load_audio(audio_path)
        inputs = processor(text=text, audio=[audio], return_tensors="pt", padding=True).to(device)

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=512, do_sample=False)

        response = processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        pred = parse_answer(response, choices)

        correct_sm = string_match(gt_answer, pred, choices)

        results.append({
            "id": sample["id"],
            "task": sample["task"],
            "sub_category": sample.get("sub-category", ""),
            "gt": gt_answer,
            "pred": pred,
            "response": response[:300],
            "correct": correct_sm,
        })

    # Save per-GPU results
    out_path = os.path.join(args.output, f"results_gpu{rank}.json")
    os.makedirs(args.output, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[GPU {rank}] Done. {sum(r['correct'] for r in results)}/{len(results)} correct")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mmau_dir", default="/home1/irteam/Qwen2Audio-GRPO/_DATASETS/MMAU")
    parser.add_argument("--output", default="eval_results/mmau_grpo_r1aqa_think")
    parser.add_argument("--num_gpus", type=int, default=None)
    args = parser.parse_args()

    with open(os.path.join(args.mmau_dir, "test_mini.json")) as f:
        data = json.load(f)

    print(f"Total samples: {len(data)}")

    # Detect available GPUs
    if args.num_gpus is None:
        args.num_gpus = torch.cuda.device_count()
    print(f"Using {args.num_gpus} GPUs")

    # Split samples across GPUs
    shards = [[] for _ in range(args.num_gpus)]
    for i, sample in enumerate(data):
        shards[i % args.num_gpus].append(sample)

    if args.num_gpus == 1:
        worker(0, args, shards[0])
    else:
        mp.set_start_method("spawn", force=True)
        processes = []
        for rank in range(args.num_gpus):
            p = mp.Process(target=worker, args=(rank, args, shards[rank]))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()

    # Merge results
    all_results = []
    for rank in range(args.num_gpus):
        path = os.path.join(args.output, f"results_gpu{rank}.json")
        if os.path.exists(path):
            with open(path) as f:
                all_results.extend(json.load(f))

    # Compute accuracy per task
    from collections import defaultdict
    task_correct = defaultdict(int)
    task_total = defaultdict(int)
    for r in all_results:
        task_correct[r["task"]] += int(r["correct"])
        task_total[r["task"]] += 1

    print("\n=== MMAU Test-mini Results ===")
    for task in ["sound", "music", "speech"]:
        acc = task_correct[task] / task_total[task] * 100 if task_total[task] > 0 else 0
        print(f"  {task:8s}: {task_correct[task]:3d}/{task_total[task]:3d} = {acc:.2f}%")

    total_c = sum(task_correct.values())
    total_n = sum(task_total.values())
    print(f"  {'Average':8s}: {total_c:3d}/{total_n:3d} = {total_c/total_n*100:.2f}%")

    # Save merged
    with open(os.path.join(args.output, "results_all.json"), "w") as f:
        json.dump({
            "results": all_results,
            "accuracy": {t: task_correct[t]/task_total[t]*100 for t in ["sound", "music", "speech"]},
            "average": total_c / total_n * 100,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved to {args.output}/results_all.json")


if __name__ == "__main__":
    main()
