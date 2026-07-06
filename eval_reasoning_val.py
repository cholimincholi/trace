#!/usr/bin/env python3
"""Reasoning val evaluation: answer accuracy + Hungarian timeline score.

Uses our own val 499 (sft_mcq_v2_val_think.json) which has both:
  - choice text gt_answer
  - all_segments timeline GT (parsed from <think> in text)

Outputs:
  - per-subtask: answer_acc, timeline_H mean
  - overall metrics
  - reward = answer_correct × exp(-β × (1 − H))  (β=1.0)
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import numpy as np
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment

from eval_trea import (
    chunk_audio, prepare_batch_inputs, load_audio, MODEL_PATH,
    make_prompt_r1aqa,
)
from models.model import load_model

VAL_ANN = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_val_think.json"


# ──────────────────────────── Parsing ────────────────────────────

def parse_think_segments(text):
    m = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    if not m:
        m = re.search(r'<think>(.*)', text, re.DOTALL)
    if not m:
        return []
    segs = []
    for mm in re.finditer(r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:', m.group(1)):
        s, e = float(mm.group(1)), float(mm.group(2))
        if e > s:
            segs.append((s, e))
    return segs


def parse_answer(text, fallback_full=False):
    m = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if m: return m.group(1).strip()
    return text.strip() if fallback_full else ""


def _toks(s):
    s = re.sub(r"[_,'\"]+", " ", str(s).lower())
    return set(re.findall(r"\b\w+\b", s))


def best_choice_match(text, choices):
    """Lex-based: pick choice whose tokens are most covered by text. Returns choice text or ''."""
    if not choices: return text.strip()
    tt = _toks(text)
    if not tt: return ""
    best, best_n = "", 0
    for c in choices:
        ct = _toks(c)
        if not ct: continue
        ov = len(ct & tt)
        # require majority of choice tokens covered
        if ov > best_n and ov >= max(1, len(ct)//2):
            best_n = ov; best = c
    return best


def normalize_text(s):
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".,!?;:'\"")


def compute_tiou(p, g, dur):
    inter = max(0, min(p[1], g[1]) - max(p[0], g[0]))
    union = max(p[1], g[1]) - min(p[0], g[0])
    iou = inter / union if union > 0 else 0.0
    if iou == 0 or dur <= 0:
        return 0.0
    sp = max(0.0, 1.0 - abs(p[0] - g[0]) / dur)
    ep = max(0.0, 1.0 - abs(p[1] - g[1]) / dur)
    return iou * sp * ep


def hungarian_tiou(pred, gt, dur):
    if not pred or not gt or dur <= 0:
        return 0.0
    M = np.zeros((len(pred), len(gt)))
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            M[i, j] = compute_tiou(p, g, dur)
    r, c = linear_sum_assignment(-M)
    return float(sum(M[i, j] for i, j in zip(r, c)) / max(len(pred), len(gt)))


# ──────────────────────────── Main ────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--output", required=True)
    parser.add_argument("--val_ann", default=VAL_ANN)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--no_lora", action="store_true")
    parser.add_argument("--explicit_task", action="store_true")
    parser.add_argument("--direct", action="store_true",
                        help="Use direct prompt (no <think>) for raw-model baseline")
    parser.add_argument("--beta", type=float, default=1.0)
    args = parser.parse_args()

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

    data = json.load(open(args.val_ann))
    ann = data.get("annotation", data) if isinstance(data, dict) else data
    ann = [s for s in ann if os.path.exists(s["path"])]
    print(f"Val samples: {len(ann)}")

    os.makedirs(args.output, exist_ok=True)
    results = []
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    n_batches = (len(ann) + args.batch_size - 1) // args.batch_size

    for bi in tqdm(range(n_batches), desc="Reasoning val"):
        batch = ann[bi * args.batch_size : (bi + 1) * args.batch_size]
        bc, bp, bm = [], [], []
        for s in batch:
            try:
                wav = load_audio(s["path"])
            except Exception:
                continue
            # Parse choices from options field or Q text
            choices = s.get("options") or s.get("choices")
            if isinstance(choices, str):
                try:
                    choices = json.loads(choices)
                except Exception:
                    pass
            # Construct prompt (R1-AQA style with optional explicit_task prefix)
            # Use the question portion of Q (before "Please choose")
            q_text = s.get("Q", "")
            q_main = re.split(r"Please choose", q_text)[0].strip()
            if args.direct:
                prompt = (f"{q_main} "
                          f"Please choose the answer from the following options: {choices}. "
                          f"Respond with only the chosen option text.")
            else:
                prompt = make_prompt_r1aqa(q_main, choices, explicit_task=args.explicit_task)
            bc.append(chunk_audio(wav))
            bp.append(prompt)
            bm.append(s)
        if not bc:
            continue
        inputs = prepare_batch_inputs(processor, bc, bp, device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                input_features=inputs["input_features"],
                feature_attention_mask=inputs["feature_attention_mask"],
                n_chunks=inputs["n_chunks"], **gen_kwargs,
            )
        new_ids = gen[:, inputs["input_ids"].shape[1]:]
        resps = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)
        for s, resp in zip(bm, resps):
            gt_text = s.get("text", "")
            gt_ans = parse_answer(gt_text)
            gt_segs = parse_think_segments(gt_text)
            duration = float(s.get("total_duration", 0) or s.get("duration", 0))
            choices_s = s.get("options") or s.get("choices") or []
            if isinstance(choices_s, str):
                try: choices_s = json.loads(choices_s)
                except: choices_s = []
            if args.direct:
                pred_ans = best_choice_match(resp, choices_s)
            else:
                pred_ans = parse_answer(resp)
            pred_segs = parse_think_segments(resp)
            ac = 1.0 if normalize_text(pred_ans) == normalize_text(gt_ans) else 0.0
            H = hungarian_tiou(pred_segs, gt_segs, duration)
            ef = float(np.exp(-args.beta * (1.0 - H)))
            results.append({
                "recipe_id": s.get("recipe_id", ""),
                "subtask": s.get("subtask", ""),
                "gt_answer": gt_ans,
                "pred_answer": pred_ans,
                "answer_correct": int(ac),
                "n_pred_segs": len(pred_segs),
                "n_gt_segs": len(gt_segs),
                "duration": duration,
                "timeline_H": H,
                "exp_factor": ef,
                "reward": ac * ef,
                "response": resp[:400],
            })

    # Aggregate by subtask
    from collections import defaultdict
    by_sub = defaultdict(list)
    for r in results:
        by_sub[r["subtask"]].append(r)

    def stats(group):
        if not group:
            return {}
        return {
            "n": len(group),
            "answer_acc": float(np.mean([r["answer_correct"] for r in group])),
            "timeline_H_mean": float(np.mean([r["timeline_H"] for r in group])),
            "timeline_H_median": float(np.median([r["timeline_H"] for r in group])),
            "exp_factor_mean": float(np.mean([r["exp_factor"] for r in group])),
            "reward_mean": float(np.mean([r["reward"] for r in group])),
            "n_segs_pred_mean": float(np.mean([r["n_pred_segs"] for r in group])),
            "n_segs_gt_mean": float(np.mean([r["n_gt_segs"] for r in group])),
        }

    summary = {"overall": stats(results)}
    for sub, group in sorted(by_sub.items()):
        summary[sub] = stats(group)

    json.dump(summary, open(os.path.join(args.output, "summary.json"), "w"), indent=2)
    json.dump(results, open(os.path.join(args.output, "all_results.json"), "w"), indent=2, ensure_ascii=False)
    print("\n=== Summary ===")
    for k, v in summary.items():
        if not v:
            continue
        print(f"[{k}] n={v['n']}  acc={v['answer_acc']*100:.2f}%  H={v['timeline_H_mean']:.4f}  exp_factor={v['exp_factor_mean']:.4f}  reward={v['reward_mean']:.4f}")
        print(f"  segs pred {v['n_segs_pred_mean']:.2f} vs gt {v['n_segs_gt_mean']:.2f}")


if __name__ == "__main__":
    main()
