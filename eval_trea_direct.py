#!/usr/bin/env python3
"""TREA eval with direct prompt (no think forcing). Fair raw baseline."""
import argparse, json, os, csv, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_trea import (
    chunk_audio, prepare_batch_inputs, parse_answer,
    load_audio, load_trea, MODEL_PATH, TREA_DIR,
)
import torch
from tqdm import tqdm
from models.model import load_model
from collections import defaultdict


def make_prompt_direct(question, choices):
    """Direct prompt — no think forcing."""
    return f"{question} Please choose the correct answer from: {choices}."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--no_lora", action="store_true")
    parser.add_argument("--subtasks", nargs="+", default=["order", "count", "duration"])
    args = parser.parse_args()

    device = torch.device("cuda")
    config = {
        "model_path": args.model_path,
        "lora": False if args.no_lora else True,
        "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
        "freeze_audio_tower": True, "freeze_projector": False,
        "ckpt": args.ckpt,
    }
    model, processor = load_model(config)
    model = model.to(device).eval()
    os.makedirs(args.output, exist_ok=True)

    all_results = []
    sub_summary = {}
    for sub in args.subtasks:
        samples = load_trea(sub)
        print(f"[{sub}] {len(samples)} samples")
        gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
        results = []
        n_batches = (len(samples) + args.batch_size - 1) // args.batch_size
        for bi in tqdm(range(n_batches), desc=sub):
            batch = samples[bi*args.batch_size:(bi+1)*args.batch_size]
            bc, bp, bm = [], [], []
            for s in batch:
                try: wav = load_audio(s["audio_path"])
                except: continue
                prompt = make_prompt_direct(s["question"], s["choices"])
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
                    "id": s["id"], "subtask": sub, "question": s["question"], "choices": s["choices"],
                    "correct_idx": s["correct_idx"], "correct_text": s["correct_text"],
                    "pred_idx": int(pi), "pred_text": s["choices"][pi] if 0 <= pi < 4 else "<no_match>",
                    "response": resp[:200], "correct": bool(correct),
                })
        no_match = sum(1 for r in results if r["pred_idx"] < 0)
        acc = sum(r["correct"] for r in results) / max(len(results), 1)
        print(f"[{sub}] Acc: {acc*100:.2f}%  no_match: {no_match}")
        sub_summary[sub] = {"n": len(results), "acc": acc, "no_match": no_match}
        all_results.extend(results)

    overall_acc = sum(r["correct"] for r in all_results) / max(len(all_results), 1)
    sub_summary["overall"] = {"n": len(all_results), "acc": overall_acc}
    json.dump(sub_summary, open(os.path.join(args.output, "summary.json"), "w"), indent=2)
    json.dump(all_results, open(os.path.join(args.output, "all_results.json"), "w"), indent=2, ensure_ascii=False)
    print(f"\n=== Overall: {overall_acc*100:.2f}% ===")


if __name__ == "__main__":
    main()
