#!/usr/bin/env python3
"""MMAU Temporal Event Reasoning subset evaluation.

Filters MMAU test_mini.json by sub-category="Temporal Event Reasoning" (~109 samples).
R1-AQA prompt format. Token-based answer matching.
"""
import argparse, json, os, re, sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # for deterministic cuBLAS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_trea import (
    make_prompt_r1aqa, chunk_audio, prepare_batch_inputs, parse_answer,
    load_audio, tokenize, MODEL_PATH,
)
import torch
from tqdm import tqdm
from models.model import load_model

MMAU_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/MMAU"


def load_mmau_temporal():
    data = json.load(open(os.path.join(MMAU_DIR, "test_mini.json")))
    out = []
    for s in data:
        sub = s.get("sub-category", s.get("subcategory", ""))
        if "Temporal Event Reasoning" not in sub:
            continue
        choices = s.get("choices")
        if isinstance(choices, str):
            try: choices = json.loads(choices)
            except: continue
        if not isinstance(choices, list) or len(choices) != 4:
            continue
        ans_text = s.get("answer", "")
        if ans_text not in choices:
            continue  # skip if answer not in choices
        correct_idx = choices.index(ans_text)
        audio_file = s.get("audio_file") or s.get("audio_id", "")
        audio_path = os.path.join(MMAU_DIR, "audio", audio_file) if not audio_file.startswith("/") else audio_file
        out.append({
            "id": s.get("id", str(len(out))),
            "question": s["question"],
            "choices": choices,
            "correct_idx": correct_idx,
            "correct_text": ans_text,
            "audio_path": audio_path,
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--no_lora", action="store_true")
    parser.add_argument("--explicit_task", action="store_true",
                        help="Prepend [Task: Audio Reasoning] tag (matches explicit-task SFT)")
    parser.add_argument("--no_think", action="store_true",
                        help="Drop <think> instruction → plain MCQ (for raw/base baselines)")
    args = parser.parse_args()

    # Deterministic mode: same model → same result across GPUs/runs (greedy argmax
    # otherwise flips on borderline logits due to GPU float non-determinism).
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    device = torch.device("cuda")
    config = {
        "model_path": args.model_path,
        "lora": False if args.no_lora else True,
        "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
        "freeze_audio_tower": True, "freeze_projector": False,
        "ckpt": args.ckpt,
    }
    print(f"Loading: ckpt={args.ckpt}")
    model, processor = load_model(config)
    model = model.to(device).eval()

    samples = load_mmau_temporal()
    # Filter out missing audio
    samples = [s for s in samples if os.path.exists(s["audio_path"])]
    print(f"Total MMAU temporal samples with audio: {len(samples)}")

    os.makedirs(args.output, exist_ok=True)
    results = []
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    n_batches = (len(samples) + args.batch_size - 1) // args.batch_size

    for bi in tqdm(range(n_batches), desc="MMAU-temp"):
        batch = samples[bi*args.batch_size:(bi+1)*args.batch_size]
        bc, bp, bm = [], [], []
        for s in batch:
            try: wav = load_audio(s["audio_path"])
            except: continue
            prompt = make_prompt_r1aqa(s["question"], s["choices"], explicit_task=args.explicit_task, no_think=args.no_think)
            bc.append(chunk_audio(wav)); bp.append(prompt); bm.append(s)
        if not bc: continue
        inputs = prepare_batch_inputs(processor, bc, bp, device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                input_features=inputs["input_features"], feature_attention_mask=inputs["feature_attention_mask"],
                n_chunks=inputs["n_chunks"], **gen_kwargs,
            )
        new_ids = gen[:, inputs["input_ids"].shape[1]:]
        resps = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)
        for s, resp in zip(bm, resps):
            pi = parse_answer(resp, s["choices"])
            correct = pi == s["correct_idx"]
            results.append({
                "id": s["id"], "question": s["question"], "choices": s["choices"],
                "correct_idx": s["correct_idx"], "correct_text": s["correct_text"],
                "pred_idx": int(pi), "pred_text": s["choices"][pi] if 0<=pi<4 else "<no_match>",
                "response": resp[:300], "correct": bool(correct),
            })
    acc = sum(r["correct"] for r in results) / max(len(results), 1)
    no_match = sum(1 for r in results if r["pred_idx"] < 0)
    print(f"\nMMAU Temporal Acc: {acc*100:.2f}%  ({sum(r['correct'] for r in results)}/{len(results)})  no_match: {no_match}")
    summary = {"n": len(results), "acc": acc, "no_match": no_match}
    json.dump(summary, open(os.path.join(args.output, "summary.json"), "w"), indent=2)
    json.dump(results, open(os.path.join(args.output, "all_results.json"), "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
