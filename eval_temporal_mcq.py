#!/usr/bin/env python3
"""Generic temporal MCQ eval over one or more json files (MMAU-Temporal schema).

Each input json: {"samples": [{question, choices[4], answer, source, axis,
audio_path}]}. audio_path is resolved relative to --base_dir. Uses the same
R1-AQA prompt + token answer matching as eval_trea. Reports per-source and
overall accuracy.
"""
import argparse, json, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_trea import (
    make_prompt_r1aqa, chunk_audio, prepare_batch_inputs, parse_answer,
    load_audio, MODEL_PATH,
)
import torch
from tqdm import tqdm
from models.model import load_model


def load_inputs(paths, base_dir):
    out = []
    for p in paths:
        d = json.load(open(p))
        bench = d.get("benchmark", os.path.basename(p))
        for s in d["samples"]:
            ch = s["choices"]
            if not isinstance(ch, list) or len(ch) != 4 or s["answer"] not in ch:
                continue
            ap = s["audio_path"]
            if not os.path.isabs(ap):
                ap = os.path.join(base_dir, ap)
            out.append({
                "id": s.get("id", str(len(out))),
                "question": s["question"],
                "choices": ch,
                "correct_idx": ch.index(s["answer"]),
                "correct_text": s["answer"],
                "source": s.get("source", bench),
                "axis": s.get("axis", ""),
                "audio_path": ap,
            })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--model_path", default=MODEL_PATH)
    ap.add_argument("--no_lora", action="store_true")
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--no_think", action="store_true",
                    help="Drop <think> instruction (plain MCQ prompt)")
    ap.add_argument("--explicit_task", action="store_true",
                    help="Prepend [Task: Audio Reasoning] tag (matches SFT/GRPO training)")
    args = ap.parse_args()

    device = torch.device("cuda")
    config = {
        "model_path": args.model_path,
        "lora": False if args.no_lora else True,
        "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
        "freeze_audio_tower": True, "freeze_projector": False,
        "ckpt": args.ckpt,
    }
    print(f"Loading: ckpt={args.ckpt} no_lora={args.no_lora}")
    model, processor = load_model(config)
    model = model.to(device).eval()

    samples = load_inputs(args.inputs, args.base_dir)
    samples = [s for s in samples if os.path.exists(s["audio_path"])]
    print(f"Total MCQ samples with audio: {len(samples)}")

    os.makedirs(args.output, exist_ok=True)
    results = []
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    n_batches = (len(samples) + args.batch_size - 1) // args.batch_size

    for bi in tqdm(range(n_batches), desc="MCQ"):
        batch = samples[bi*args.batch_size:(bi+1)*args.batch_size]
        bc, bp, bm = [], [], []
        for s in batch:
            try: wav = load_audio(s["audio_path"])
            except: continue
            bc.append(chunk_audio(wav))
            bp.append(make_prompt_r1aqa(s["question"], s["choices"],
                                        no_think=args.no_think, explicit_task=args.explicit_task))
            bm.append(s)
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
            results.append({
                "id": s["id"], "source": s["source"], "axis": s["axis"],
                "question": s["question"], "choices": s["choices"],
                "correct_idx": s["correct_idx"], "correct_text": s["correct_text"],
                "pred_idx": int(pi), "pred_text": s["choices"][pi] if 0 <= pi < 4 else "<no_match>",
                "response": resp[:300], "correct": bool(pi == s["correct_idx"]),
            })

    by_src = defaultdict(lambda: [0, 0])
    for r in results:
        by_src[r["source"]][0] += int(r["correct"])
        by_src[r["source"]][1] += 1
    overall_c = sum(r["correct"] for r in results)
    summary = {"overall": {"n": len(results), "acc": overall_c/max(len(results),1)},
               "by_source": {k: {"n": v[1], "acc": v[0]/max(v[1],1)} for k, v in by_src.items()}}
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))
    json.dump(summary, open(os.path.join(args.output, "summary.json"), "w"), indent=2)
    json.dump(results, open(os.path.join(args.output, "all_results.json"), "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
