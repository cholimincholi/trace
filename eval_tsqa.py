#!/usr/bin/env python3
"""TSQA (DCASE-2025 AQA, Temporal Soundscapes subset) evaluation.

Reuses the exact TREA inference path (same prompt/format/parser) so TREA and TSQA
numbers are directly comparable. TSQA dev = 660 MCQ (A/B/C/D), audio 10s.

Subset = question_type in {sound counting, sound detection, audio detection,
audio tagging, apply_frequency, apply_duration}. Reports overall accuracy +
per-question_type breakdown. Official Qwen2-Audio-7B baseline (dev) = 39.2%.

Usage:
    python eval_tsqa.py --output OUT --no_lora                 # raw Qwen2-Audio
    python eval_tsqa.py --output OUT --ckpt PATH/ckpt.pth      # TRACE / LoRA ckpt
    python eval_tsqa.py --output OUT --no_lora --no_think      # plain MCQ (non-reasoning)
"""
import argparse, json, os, re, sys, collections
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # for deterministic cuBLAS
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.model import load_model
# identical inference helpers as TREA → comparable numbers
from eval_trea import (load_audio, chunk_audio, prepare_batch_inputs,
                       make_prompt_r1aqa, parse_answer, MODEL_PATH)

DCASE_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/DCASE_AQA"
DEFAULT_JSONL = os.path.join(DCASE_DIR, "TSQA_dev.jsonl")
DEFAULT_AUDIO_ROOT = os.path.join(DCASE_DIR, "local_audio_path")

_PREFIX = re.compile(r"^\s*([A-D])\s*[\.\)]\s*")


def load_tsqa(jsonl_path, audio_root):
    samples = []
    for line in open(jsonl_path):
        r = json.loads(line)
        # "A. text" -> strip letter prefix to option text; keep letter for gold idx
        choices = [_PREFIX.sub("", c).strip() for c in r["choice"]]
        m = _PREFIX.match(r["answer"].strip())
        if m:
            correct_idx = ord(m.group(1).upper()) - ord("A")
        else:  # fallback: match answer text to a choice
            ans = _PREFIX.sub("", r["answer"]).strip().lower()
            correct_idx = next((i for i, c in enumerate(choices) if c.lower() == ans), -1)
        aid = r["id"]
        samples.append({
            "id": aid,
            "subtask": r.get("question_type", "?"),     # group key for breakdown
            "question": r["question"],
            "choices": choices,
            "correct_idx": correct_idx,
            "correct_text": choices[correct_idx] if 0 <= correct_idx < len(choices) else "?",
            "audio_path": os.path.join(audio_root, "dev", f"{aid}.wav"),
        })
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="LoRA ckpt path (omit for raw)")
    p.add_argument("--model_path", default=MODEL_PATH)
    p.add_argument("--output", required=True)
    p.add_argument("--jsonl", default=DEFAULT_JSONL)
    p.add_argument("--audio_root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--no_repeat_ngram_size", type=int, default=0,
                   help="block repeated n-grams to avoid greedy degeneration loops (0=off)")
    p.add_argument("--repetition_penalty", type=float, default=1.0,
                   help="soft penalty on repeated tokens (1.0=off)")
    p.add_argument("--lettered", action="store_true",
                   help="present standard A/B/C/D lettered MCQ and ask for the letter")
    p.add_argument("--no_lora", action="store_true")
    p.add_argument("--explicit_task", action="store_true")
    p.add_argument("--no_think", action="store_true")
    p.add_argument("--strict_option", action="store_true",
                   help="force answer to be exactly one listed option (verbatim)")
    args = p.parse_args()

    # deterministic mode (mirror eval_mmau_temporal.py)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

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

    samples = load_tsqa(args.jsonl, args.audio_root)
    print(f"TSQA: {len(samples)} samples  | gold parse fail: {sum(1 for s in samples if s['correct_idx'] < 0)}")
    missing = sum(1 for s in samples if not os.path.exists(s["audio_path"]))
    if missing:
        print(f"WARNING: {missing} audio files missing under {args.audio_root}/dev/")

    os.makedirs(args.output, exist_ok=True)
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    if args.no_repeat_ngram_size > 0:
        gen_kwargs["no_repeat_ngram_size"] = args.no_repeat_ngram_size
    if args.repetition_penalty and args.repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = args.repetition_penalty
    results = []
    n_batches = (len(samples) + args.batch_size - 1) // args.batch_size

    for bi in tqdm(range(n_batches), desc="TSQA"):
        batch = samples[bi * args.batch_size:(bi + 1) * args.batch_size]
        batch_chunks, batch_prompts, batch_meta = [], [], []
        for s in batch:
            if not os.path.exists(s["audio_path"]):
                continue
            try:
                wav = load_audio(s["audio_path"])
            except Exception:
                continue
            batch_chunks.append(chunk_audio(wav))
            if args.lettered:
                prefix = "[Task: Audio Reasoning]\n" if args.explicit_task else ""
                letters = [chr(ord('A') + i) for i in range(len(s["choices"]))]
                opts = "\n".join(f"{L}. {c}" for L, c in zip(letters, s["choices"]))
                instr = ("Output the final answer in <answer> </answer>." if args.no_think else
                         "Output the thinking process in <think> </think> and final answer in <answer> </answer>.")
                prompt = (f"{prefix}{s['question']}\n{opts}\n"
                          f"Answer with the option's letter (A, B, C, or D). {instr}")
                batch_prompts.append(prompt)
            else:
                batch_prompts.append(make_prompt_r1aqa(s["question"], s["choices"],
                                                       explicit_task=args.explicit_task,
                                                       no_think=args.no_think,
                                                       strict_option=args.strict_option))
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
        new_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
        responses = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)
        for s, resp in zip(batch_meta, responses):
            pred_idx = parse_answer(resp, s["choices"])
            results.append({
                "id": s["id"], "question_type": s["subtask"],
                "question": s["question"], "choices": s["choices"],
                "correct_idx": s["correct_idx"], "correct_text": s["correct_text"],
                "pred_idx": int(pred_idx),
                "pred_text": s["choices"][pred_idx] if 0 <= pred_idx < len(s["choices"]) else "<no_match>",
                "response": resp[:800],
                "correct": bool(pred_idx == s["correct_idx"]),
            })

    n = len(results)
    acc = sum(r["correct"] for r in results) / max(n, 1)
    no_match = sum(1 for r in results if r["pred_idx"] < 0)
    print(f"\n=== TSQA overall: {acc*100:.2f}%  ({sum(r['correct'] for r in results)}/{n})  no_match: {no_match} ===")
    print(f"(Qwen2-Audio-7B official dev baseline = 39.2%)")

    # per-question_type breakdown
    by = collections.defaultdict(lambda: [0, 0])
    for r in results:
        by[r["question_type"]][0] += int(r["correct"]); by[r["question_type"]][1] += 1
    print("\nper question_type:")
    bd = {}
    for qt, (c, t) in sorted(by.items()):
        print(f"  {qt:20s}: {100*c/max(t,1):5.1f}%  ({c}/{t})")
        bd[qt] = {"acc": c / max(t, 1), "n": t, "correct": c}

    summary = {"overall_acc": acc, "n": n, "no_match": no_match,
               "baseline_qwen2audio_dev": 0.392, "by_question_type": bd,
               "ckpt": args.ckpt, "no_lora": args.no_lora, "no_think": args.no_think}
    json.dump(results, open(os.path.join(args.output, "tsqa_results.json"), "w"),
              indent=2, ensure_ascii=False)
    json.dump(summary, open(os.path.join(args.output, "tsqa_summary.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"\nsaved -> {args.output}/tsqa_results.json, tsqa_summary.json")


if __name__ == "__main__":
    main()
