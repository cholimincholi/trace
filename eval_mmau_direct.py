#!/usr/bin/env python3
"""MMAU eval with DIRECT inference prompt (no think forcing).

Matches R1-AQA paper's "DirectInference" baseline measurement style.
Prompt = just question + choices.
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_trea import (
    chunk_audio, prepare_batch_inputs, parse_answer,
    load_audio, MODEL_PATH,
)
import torch
from tqdm import tqdm
from models.model import load_model
from collections import defaultdict

MMAU_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/MMAU"


def make_prompt_direct(question, choices):
    """Direct prompt: question + choices only, no think instruction."""
    return f"{question} Please choose the correct answer from: {choices}."


def load_mmau_all():
    data = json.load(open(os.path.join(MMAU_DIR, "test_mini.json")))
    out = []
    for s in data:
        cat = s.get("task", s.get("category", "?"))
        if cat not in ("sound", "music", "speech"):
            continue
        choices = s.get("choices")
        if isinstance(choices, str):
            try: choices = json.loads(choices)
            except: continue
        if not isinstance(choices, list) or len(choices) != 4:
            continue
        ans_text = s.get("answer", "")
        if ans_text not in choices:
            continue
        correct_idx = choices.index(ans_text)
        audio_file = s.get("audio_file") or s.get("audio_id", "")
        audio_path = os.path.join(MMAU_DIR, "audio", audio_file) if not audio_file.startswith("/") else audio_file
        out.append({
            "id": s.get("id", ""),
            "category": cat,
            "sub_category": s.get("sub-category", s.get("subcategory", "")),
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
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--no_lora", action="store_true")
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

    samples = load_mmau_all()
    samples = [s for s in samples if os.path.exists(s["audio_path"])]
    print(f"Total: {len(samples)}")

    os.makedirs(args.output, exist_ok=True)
    results = []
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    n_batches = (len(samples) + args.batch_size - 1) // args.batch_size

    for bi in tqdm(range(n_batches), desc="MMAU-direct"):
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
                "id": s["id"], "category": s["category"],
                "correct_idx": s["correct_idx"], "correct_text": s["correct_text"],
                "pred_idx": int(pi), "pred_text": s["choices"][pi] if 0 <= pi < 4 else "<no_match>",
                "response": resp[:200], "correct": bool(correct),
            })

    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)

    summary = {"overall": {"n": len(results), "acc": sum(r["correct"] for r in results) / max(len(results), 1)}}
    for cat, rs in by_cat.items():
        summary[cat] = {"n": len(rs), "acc": sum(r["correct"] for r in rs) / len(rs),
                        "no_match": sum(1 for r in rs if r["pred_idx"] < 0)}

    json.dump(summary, open(os.path.join(args.output, "summary.json"), "w"), indent=2)
    json.dump(results, open(os.path.join(args.output, "all_results.json"), "w"), indent=2, ensure_ascii=False)

    print(f"\n=== Overall: {summary['overall']['acc']*100:.2f}% ===")
    for cat in ["sound", "music", "speech"]:
        if cat in summary:
            s = summary[cat]
            print(f"  {cat:10}: {s['acc']*100:.2f}%  no_match={s['no_match']}")


if __name__ == "__main__":
    main()
