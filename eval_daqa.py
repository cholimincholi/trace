#!/usr/bin/env python3
"""DAQA (Diagnostic Audio Question Answering, Fayek & Johnson 2020) evaluation.

DAQA is a synthetic temporal-reasoning AQA diagnostic: sequences of natural
sound events with programmatically generated open-ended questions (existence,
ordering, counting, duration/loudness comparison). Answers are a closed
vocabulary (yes/no, number-words, sound/source names). Official metric =
exact-match accuracy, reported overall + per question template.

This is a best-effort local reproduction: 399/400 source events recovered
(c004_19 / YouTube 7qnX0WB1x1k is dead in AudioSet); per-event loudness was
recomputed from the rebuilt wavs (see recompute_loudness.py) so loudness
questions stay consistent with the rendered audio. Treat as a controlled
temporal probe, not the byte-identical published DAQA.

Reuses the exact TREA/TSQA inference path (same model loader, chunking,
think/answer format) so numbers are comparable across our benchmarks.

Usage:
    python eval_daqa.py --output OUT --no_lora --no_think          # raw Qwen2-Audio baseline
    python eval_daqa.py --output OUT --ckpt PATH/ckpt.pth          # TRACE / LoRA ckpt
"""
import argparse, json, os, re, sys, collections
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.model import load_model
from eval_trea import (load_audio, chunk_audio, prepare_batch_inputs, MODEL_PATH)

DAQA_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/DAQA/daqa-dataset"
DEFAULT_QA = os.path.join(DAQA_DIR, "daqa_test_questions_answers.json")
DEFAULT_AUDIO_ROOT = os.path.join(DAQA_DIR, "audio/test")

_WORD2NUM = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
     "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
     "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])}


def make_prompt(question, choices=None, no_think=False, explicit_task=False):
    """DAQA prompt. With choices -> R1-AQA MCQ format (same as TREA/TSQA);
    without -> open-ended single word/number."""
    prefix = "[Task: Audio Reasoning]\n" if explicit_task else ""
    instr = ("Output the final answer in <answer> </answer>." if no_think else
             "Output the thinking process in <think> </think> "
             "and final answer in <answer> </answer>.")
    if choices:
        return (f"{prefix}{question} "
                f"Please choose the answer from the following options: {choices}. {instr}")
    return (f"{prefix}{question} "
            f"Answer with a single word or number. {instr}")


def normalize(s):
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)             # drop punctuation
    s = re.sub(r"\b(a|an|the)\b", " ", s)      # drop articles
    s = re.sub(r"\s+", " ", s).strip()
    return s


def to_canonical(s):
    """Canonicalize for exact-match: collapse number-word<->digit."""
    s = normalize(s)
    if s in _WORD2NUM:
        return str(_WORD2NUM[s])
    if re.fullmatch(r"\d+", s):
        return str(int(s))
    return s


def extract_answer(resp):
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", resp, re.S | re.I)
    if m:
        cand = m.group(1)
    else:                                       # fallback: strip think, take tail
        cand = re.sub(r"<think>.*?</think>", " ", resp, flags=re.S | re.I)
        cand = cand.strip().splitlines()[-1] if cand.strip() else ""
    # answers are single token/short phrase; take first 4 words max
    cand = normalize(cand)
    return cand


def is_correct(pred_raw, gold):
    pred = extract_answer(pred_raw)
    g = normalize(gold)
    if to_canonical(pred) == to_canonical(g):
        return True
    # gold may be multi-word sound name ("fire truck"); accept if gold phrase
    # appears as a standalone span in the (short) predicted answer
    if g and re.search(rf"\b{re.escape(g)}\b", pred):
        return True
    return False


def template_group(name):
    n = name.lower()
    if "compare" in n or "_than" in n or "same" in n:
        return "compare"
    if name.startswith("how_many") or "count" in n or "number_of" in n:
        return "count"
    if "what" in n or "which" in n or "query" in n:
        return "query"
    return "exist"   # was_there / were_there / etc.


_NUMWORDS = ["zero","one","two","three","four","five","six","seven","eight","nine","ten"]

def _build_choices(group, gold, query_pool, rng):
    """R1-AQA options per DAQA group. yes/no -> 2-way; count/query -> gold + 3 distractors."""
    g = str(gold).lower().strip()
    if group in ("exist", "compare"):
        return ["yes", "no"]
    if group == "count":
        pool = [w for w in _NUMWORDS if w != g]
        rng.shuffle(pool)
        opts = list({g, *pool[:3]})
        rng.shuffle(opts)
        return opts
    if group == "query":
        pool = [a for a in query_pool if a != g]
        rng.shuffle(pool)
        opts = list({g, *pool[:3]})
        rng.shuffle(opts)
        return opts
    return None

def load_daqa(qa_path, audio_root, mcq=False):
    import random as _random
    data = json.load(open(qa_path))
    qs = data["questions"] if "questions" in data else data
    # query answer pool (distinct readable names) for distractors
    query_pool = sorted({str(q["answer"]) for q in qs
                         if template_group(q.get("question_template","?")) == "query"})
    samples = []
    for q in qs:
        grp = template_group(q.get("question_template", "?"))
        ch = None
        if mcq:
            rng = _random.Random(hash((q.get("audio_index"), q["question"])) & 0xffffffff)
            ch = _build_choices(grp, str(q["answer"]), query_pool, rng)
        samples.append({
            "id": q.get("audio_index"),
            "audio_path": os.path.join(audio_root, q["audio_filename"]),
            "question": q["question"],
            "answer": str(q["answer"]),
            "template": q.get("question_template", "?"),
            "choices": ch,
        })
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--model_path", default=MODEL_PATH)
    p.add_argument("--output", required=True)
    p.add_argument("--qa", default=DEFAULT_QA)
    p.add_argument("--audio_root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=0, help="eval only first N (smoke test)")
    p.add_argument("--shard", type=int, default=0, help="this shard index (multi-GPU)")
    p.add_argument("--n_shards", type=int, default=1, help="total shards for multi-GPU split")
    p.add_argument("--no_lora", action="store_true")
    p.add_argument("--no_think", action="store_true")
    p.add_argument("--explicit_task", action="store_true")
    p.add_argument("--mcq", action="store_true", help="R1-AQA MCQ format with options (yes/no, count, query)")
    args = p.parse_args()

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

    samples = load_daqa(args.qa, args.audio_root, mcq=args.mcq)
    if args.limit:
        samples = samples[:args.limit]
    if args.n_shards > 1:
        samples = samples[args.shard::args.n_shards]
        print(f"[shard {args.shard}/{args.n_shards}] {len(samples)} questions")
    missing = sum(1 for s in samples if not os.path.exists(s["audio_path"]))
    print(f"DAQA: {len(samples)} questions | missing audio: {missing}")

    os.makedirs(args.output, exist_ok=True)
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    results = []
    n_batches = (len(samples) + args.batch_size - 1) // args.batch_size

    for bi in tqdm(range(n_batches), desc="DAQA"):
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
            batch_prompts.append(make_prompt(s["question"], choices=s.get("choices"),
                                             no_think=args.no_think,
                                             explicit_task=args.explicit_task))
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
            ok = is_correct(resp, s["answer"])
            results.append({
                "id": s["id"], "template": s["template"],
                "group": template_group(s["template"]),
                "question": s["question"], "gold": s["answer"],
                "pred": extract_answer(resp), "response": resp[:600],
                "correct": bool(ok),
            })

    n = len(results)
    acc = sum(r["correct"] for r in results) / max(n, 1)
    print(f"\n=== DAQA overall: {acc*100:.2f}%  ({sum(r['correct'] for r in results)}/{n}) ===")

    by_g = collections.defaultdict(lambda: [0, 0])
    by_t = collections.defaultdict(lambda: [0, 0])
    for r in results:
        by_g[r["group"]][0] += r["correct"]; by_g[r["group"]][1] += 1
        by_t[r["template"]][0] += r["correct"]; by_t[r["template"]][1] += 1
    print("\nby group:")
    for g, (c, t) in sorted(by_g.items()):
        print(f"  {g:10s}: {100*c/max(t,1):5.1f}%  ({c}/{t})")
    print("\nby template:")
    for t_, (c, t) in sorted(by_t.items()):
        print(f"  {t_:32s}: {100*c/max(t,1):5.1f}%  ({c}/{t})")

    summary = {"overall_acc": acc, "n": n,
               "by_group": {g: {"acc": c / max(t, 1), "n": t} for g, (c, t) in by_g.items()},
               "by_template": {t_: {"acc": c / max(t, 1), "n": t} for t_, (c, t) in by_t.items()},
               "ckpt": args.ckpt, "no_lora": args.no_lora, "no_think": args.no_think}
    json.dump(results, open(os.path.join(args.output, "daqa_results.json"), "w"), indent=2, ensure_ascii=False)
    json.dump(summary, open(os.path.join(args.output, "daqa_summary.json"), "w"), indent=2, ensure_ascii=False)
    print(f"\nsaved -> {args.output}/daqa_results.json, daqa_summary.json")


if __name__ == "__main__":
    main()
