#!/usr/bin/env python3
"""TREA evaluation with R1-AQA prompt format.

Loads TREA CSVs (order, count, duration), evaluates a model on MCQ,
parses predictions via token-based matching.

Usage:
    python eval_trea.py --ckpt PATH/to/checkpoint.pth --output OUTPUT_DIR \
        --model_path /home1/irteam/.cache/.../Qwen2-Audio-7B-Instruct \
        --no_lora        (for raw vanilla model)
"""
import argparse, json, os, re, sys, csv
from pathlib import Path

import numpy as np
import torch
import librosa
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.model import load_model

MODEL_PATH = "/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
TREA_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA/TREA_dataset"
SAMPLE_RATE = 16000


def load_audio(path):
    audio, sr = librosa.load(path, sr=SAMPLE_RATE)
    return audio


def chunk_audio(wav, window_sec=30):
    chunk_size = SAMPLE_RATE * window_sec
    n_chunks = max(1, (len(wav) + chunk_size - 1) // chunk_size)
    chunks = []
    for i in range(n_chunks):
        c = wav[i * chunk_size:(i + 1) * chunk_size]
        if len(c) < SAMPLE_RATE:
            c = np.concatenate((c, np.zeros(SAMPLE_RATE - len(c))))
        chunks.append(c.astype(np.float32))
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


def make_prompt_r1aqa(question, choices, explicit_task=False, no_think=False,
                      strict_option=False):
    """R1-AQA format prompt with choices as list.

    explicit_task=True prepends [Task: Audio Reasoning] tag (matches explicit-task SFT).
    no_think=True drops the <think> instruction → plain MCQ (for models not trained
    to reason, e.g. AMR-only grounding models).
    strict_option=True forces the answer to be exactly one listed option (verbatim),
    to stop grounding-trained models from emitting free-form continuous values.
    """
    prefix = "[Task: Audio Reasoning]\n" if explicit_task else ""
    instr = ("Output the final answer in <answer> </answer>." if no_think else
             "Output the thinking process in <think> </think> "
             "and final answer in <answer> </answer>.")
    strict = (" Your final answer must be exactly one of the listed options."
              if strict_option else "")
    return (
        f"{prefix}"
        f"{question} "
        f"Please choose the answer from the following options: {choices}. "
        f"{instr}{strict}"
    )


def tokenize(text):
    # Treat underscore/comma/quote as word boundary so 'keyboard_typing' and
    # 'Keyboard typing' tokenize identically.
    text = re.sub(r"[_,'\"]+", " ", text.lower())
    return set(re.findall(r"\b\w+\b", text))


def parse_answer(response, choices):
    """Parse choice index from model response."""
    # 1) Try <answer> tag
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", response, re.DOTALL)
    candidate_text = m.group(1).strip() if m else response.strip()

    # 2) Check letter (A/B/C/D)
    lm = re.search(r"^\(?\s*([A-D])\s*[\)\.]?\s*$", candidate_text.strip(), re.IGNORECASE)
    if lm:
        return ord(lm.group(1).upper()) - ord("A")

    # 2.5) Numeric/time match: handles "6.30s" vs option "6.3s" (trailing-zero / 's'
    #      suffix that the token matcher splits apart). Only when the candidate is a
    #      bare number (optionally with 's') and exactly one choice matches numerically.
    def _num(s):
        mm = re.match(r"^\s*([0-9]+\.?[0-9]*)\s*s?\s*$", str(s).strip())
        return float(mm.group(1)) if mm else None
    cand_num = _num(candidate_text)
    if cand_num is not None:
        hits = [i for i, c in enumerate(choices)
                if _num(c) is not None and abs(_num(c) - cand_num) < 0.05]
        if len(hits) == 1:
            return hits[0]

    # 3) Token-based match (MMAU-style)
    cand_tokens = tokenize(candidate_text)
    if cand_tokens:
        # Find choice that's fully covered and not overlapping with others
        for i, choice in enumerate(choices):
            ch_tokens = tokenize(choice)
            if not ch_tokens:
                continue
            # all choice tokens must appear in candidate
            if ch_tokens.issubset(cand_tokens):
                # check not overlapping with other choices' unique tokens
                overlap_other = False
                for j, other in enumerate(choices):
                    if i == j: continue
                    other_unique = tokenize(other) - ch_tokens
                    if other_unique & cand_tokens:
                        overlap_other = True
                        break
                if not overlap_other:
                    return i

    # 4) Fallback: any choice text substring in response
    for i, choice in enumerate(choices):
        if choice.lower().strip() in response.lower():
            return i

    return -1


def load_trea(subtask):
    csv_path = os.path.join(TREA_DIR, subtask, f"{subtask}.csv")
    samples = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            choices = [row["optionA"], row["optionB"], row["optionC"], row["optionD"]]
            correct_letter = row["correct"].strip().upper()
            correct_idx = ord(correct_letter) - ord("A")
            samples.append({
                "id": row["id"],
                "subtask": subtask,
                "question": row["question"],
                "choices": choices,
                "correct_idx": correct_idx,
                "correct_text": choices[correct_idx],
                "audio_path": os.path.join("/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA",
                                            row["audio_path"]),
            })
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=None, help="LoRA ckpt path (omit for raw model)")
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--output", required=True, help="Output dir")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--subtasks", nargs="+", default=["order", "count", "duration"])
    parser.add_argument("--no_lora", action="store_true", help="Use vanilla Qwen2-Audio (no LoRA)")
    parser.add_argument("--explicit_task", action="store_true",
                        help="Prepend [Task: Audio Reasoning] tag (matches explicit-task SFT)")
    parser.add_argument("--no_think", action="store_true",
                        help="Plain MCQ prompt without <think> instruction (for non-reasoning models)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "model_path": args.model_path,
        "lora": False if args.no_lora else True,
        "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
        "freeze_audio_tower": True, "freeze_projector": False,
        "ckpt": args.ckpt,
    }
    print(f"Loading: model={args.model_path}  ckpt={args.ckpt}  lora={config['lora']}")
    model, processor = load_model(config)
    model = model.to(device).eval()

    os.makedirs(args.output, exist_ok=True)
    all_results = []
    summary = {}

    for subtask in args.subtasks:
        samples = load_trea(subtask)
        print(f"\n[{subtask}] {len(samples)} samples")

        gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
        results = []
        n_batches = (len(samples) + args.batch_size - 1) // args.batch_size

        for bi in tqdm(range(n_batches), desc=f"{subtask}"):
            batch = samples[bi * args.batch_size : (bi + 1) * args.batch_size]
            batch_chunks, batch_prompts, batch_meta = [], [], []

            for s in batch:
                if not os.path.exists(s["audio_path"]):
                    continue
                try:
                    wav = load_audio(s["audio_path"])
                except Exception:
                    continue
                prompt = make_prompt_r1aqa(s["question"], s["choices"], explicit_task=args.explicit_task, no_think=args.no_think)
                batch_chunks.append(chunk_audio(wav))
                batch_prompts.append(prompt)
                batch_meta.append(s)

            if not batch_chunks:
                continue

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
            responses = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)

            for s, resp in zip(batch_meta, responses):
                pred_idx = parse_answer(resp, s["choices"])
                correct = pred_idx == s["correct_idx"]
                results.append({
                    "id": s["id"],
                    "subtask": s["subtask"],
                    "question": s["question"],
                    "choices": s["choices"],
                    "correct_idx": s["correct_idx"],
                    "correct_text": s["correct_text"],
                    "pred_idx": int(pred_idx),
                    "pred_text": s["choices"][pred_idx] if 0 <= pred_idx < 4 else "<no_match>",
                    "response": resp[:300],
                    "correct": bool(correct),
                })

        acc = sum(r["correct"] for r in results) / max(len(results), 1)
        no_match = sum(1 for r in results if r["pred_idx"] < 0)
        print(f"[{subtask}] Acc: {acc*100:.2f}%  ({sum(r['correct'] for r in results)}/{len(results)})  no_match: {no_match}")
        summary[subtask] = {"n": len(results), "acc": acc, "no_match": no_match}
        all_results.extend(results)

        # Save per-subtask results
        json.dump(results, open(os.path.join(args.output, f"{subtask}_results.json"), "w"),
                  indent=2, ensure_ascii=False)

    # Overall + save summary
    overall_acc = sum(r["correct"] for r in all_results) / max(len(all_results), 1)
    summary["overall"] = {"n": len(all_results), "acc": overall_acc}
    print(f"\n=== Overall: {overall_acc*100:.2f}%  ({sum(r['correct'] for r in all_results)}/{len(all_results)}) ===")
    json.dump(summary, open(os.path.join(args.output, "summary.json"), "w"), indent=2)
    json.dump(all_results, open(os.path.join(args.output, "all_results.json"), "w"),
              indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
