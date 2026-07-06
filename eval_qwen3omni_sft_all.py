"""Qwen3-Omni SFT-trained model eval on 5 benchmarks.

Reuses helpers from eval_qwen3omni_all.py, but:
  - Loads model via models.model_qwen3omni.load_model(config) so LoRA + SFT ckpt are applied.
  - Builds prompts via build_prompt_by_task (matches SFT-time format_instruction='by_task').
"""
import os, sys, time, json, re, argparse, logging
from collections import defaultdict

import torch, librosa
import numpy as np
from tqdm import tqdm

sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s",
                    datefmt="%H:%M:%S", stream=sys.stdout)

from models.model_qwen3omni import load_model
from dataset import TASK_PREFIX, TASK_FORMAT_INSTRUCTION, FORMAT_INSTRUCTION
from eval_qwen3omni_all import (
    parse_amr, iou, parse_mcq_choice,
    CM_VAL, UNAV_VAL, TUT_VAL, MMAU_DIR, TARGET_SR,
)


def build_prompt_by_task(task, Q):
    prefix = TASK_PREFIX.get(task, "")
    instr = TASK_FORMAT_INSTRUCTION.get(task, FORMAT_INSTRUCTION)
    parts = []
    if prefix: parts.append(prefix)
    parts.append(Q)
    if instr: parts.append(instr)
    return "\n".join(parts)


def run_batch(model_raw, processor, audio_paths, prompts, max_new_tokens=300):
    """Match eval_qwen3omni_all.run_batch but use thinker.generate (no audio out)."""
    audios = [librosa.load(p, sr=TARGET_SR)[0] for p in audio_paths]
    messages_list = [
        [{"role": "user", "content": [
            {"type": "audio", "audio": p},
            {"type": "text", "text": t},
        ]}]
        for p, t in zip(audio_paths, prompts)
    ]
    texts = [processor.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages_list]
    processor.tokenizer.padding_side = "left"
    inputs = processor(text=texts, audio=audios, return_tensors="pt", padding=True)
    processor.tokenizer.padding_side = "right"

    device = next(model_raw.parameters()).device
    moved = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            v = v.to(device)
            if v.is_floating_point():
                v = v.to(torch.bfloat16)
            moved[k] = v
        else:
            moved[k] = v
    with torch.no_grad():
        out_ids = model_raw.model.thinker.generate(
            **moved, max_new_tokens=max_new_tokens,
            do_sample=False, use_cache=True,
        )
    input_len = moved["input_ids"].shape[1]
    decoded = processor.batch_decode(out_ids[:, input_len:], skip_special_tokens=True)
    return decoded


def run_one(model, processor, audio_path, prompt, max_new_tokens=300):
    return run_batch(model, processor, [audio_path], [prompt], max_new_tokens)[0]


def eval_amr_style(model, processor, val_path, out_path, name, shard_idx=0, shard_total=1, batch_size=1, max_new_tokens=40):
    print(f"\n[{time.strftime('%H:%M:%S')}] === {name} ===", flush=True)
    d = json.load(open(val_path))
    ann = d['annotation'] if isinstance(d, dict) and 'annotation' in d else d
    if shard_total > 1:
        ann = [s for i, s in enumerate(ann) if i % shard_total == shard_idx]
        print(f"  shard {shard_idx}/{shard_total}: {len(ann)} samples", flush=True)
    else:
        print(f"  {len(ann)} samples", flush=True)

    results = []
    # Batched loop
    pending = []
    def _flush():
        if not pending: return
        try:
            paths = [s['path'] for s in pending]
            prompts = [build_prompt_by_task("grounding", s['Q']) for s in pending]
            outs = run_batch(model, processor, paths, prompts, max_new_tokens)
            for s, out_text in zip(pending, outs):
                gt = parse_amr(s['text'])
                if gt is None: continue
                pred = parse_amr(out_text)
                results.append({"Q": s['Q'], "gt": list(gt),
                                "pred": list(pred) if pred else None,
                                "raw_output": out_text, "iou": iou(pred, gt)})
        except Exception as e:
            print(f"  ERR batch: {e}", flush=True)
        pending.clear()

    for s in tqdm(ann, desc=name):
        if not os.path.exists(s['path']): continue
        if parse_amr(s['text']) is None: continue
        pending.append(s)
        if len(pending) >= batch_size:
            _flush()
    _flush()

    ious = [r['iou'] for r in results]
    metrics = {"mIoU": float(np.mean(ious)) if ious else 0.0, "n": len(ious),
               "R@0.3": float(np.mean([i >= 0.3 for i in ious])) if ious else 0,
               "R@0.5": float(np.mean([i >= 0.5 for i in ious])) if ious else 0,
               "R@0.7": float(np.mean([i >= 0.7 for i in ious])) if ious else 0}
    json.dump({"metrics": metrics, "results": results}, open(out_path, 'w'), indent=2)
    print(f"  mIoU={metrics['mIoU']:.4f} R@0.5={metrics['R@0.5']:.4f}", flush=True)


def eval_trea(model, processor, out_dir, batch_size=8, max_new_tokens=200, shard_idx=0, shard_total=1):
    print(f"\n[{time.strftime('%H:%M:%S')}] === TREA ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    from eval_trea import load_trea
    subtasks_all = ["order", "count", "duration"]
    # Shard across subtasks if shard_total<=3, otherwise within-subtask sampling
    if shard_total <= 3:
        subtasks = [subtasks_all[shard_idx]] if shard_idx < len(subtasks_all) else []
    else:
        subtasks = subtasks_all  # fallback
    sub_to_task = {"order": "reasoning_ordering", "count": "reasoning_counting",
                    "duration": "reasoning_duration"}
    all_results, per_summary = [], {}
    for sub in subtasks:
        try:
            ann = load_trea(sub)
        except Exception as e:
            print(f"  WARN load_trea({sub}): {e}"); continue
        # Pre-filter and prep
        prepped = []
        for s in ann:
            ap = s.get('audio_path')
            if not ap or not os.path.exists(ap): continue
            choices = s.get('choices'); gt_idx = s.get('correct_idx')
            if not choices or gt_idx is None: continue
            q_block = f"{s['question']}\nOptions:\n" + "\n".join([f"- {c}" for c in choices])
            prompt = build_prompt_by_task(sub_to_task[sub], q_block)
            prepped.append({"ap": ap, "choices": choices, "gt_idx": gt_idx,
                            "question": s['question'], "prompt": prompt})

        correct, n, no_match = 0, 0, 0
        sub_results = []
        for i in tqdm(range(0, len(prepped), batch_size), desc=f"TREA {sub}"):
            chunk = prepped[i:i+batch_size]
            try:
                outs = run_batch(model, processor, [c['ap'] for c in chunk],
                                  [c['prompt'] for c in chunk], max_new_tokens)
            except Exception as e:
                print(f"  ERR batch: {e}"); continue
            for c, out_text in zip(chunk, outs):
                pred_idx = parse_mcq_choice(out_text, c['choices'])
                if pred_idx == -1: no_match += 1
                elif pred_idx == c['gt_idx']: correct += 1
                n += 1
                sub_results.append({"subtask": sub, "Q": c['question'],
                                    "gt_idx": c['gt_idx'], "pred_idx": pred_idx,
                                    "raw_output": out_text,
                                    "correct": pred_idx == c['gt_idx']})
        acc = correct / n if n else 0
        per_summary[sub] = {"n": n, "acc": acc, "no_match": no_match}
        all_results.extend(sub_results)
        json.dump(sub_results, open(os.path.join(out_dir, f"{sub}_results.json"), 'w'), indent=2)
        print(f"  [{sub}] n={n} acc={acc:.4f} no_match={no_match}", flush=True)
    total_n = sum(s['n'] for s in per_summary.values())
    total_correct = sum(int(s['acc'] * s['n']) for s in per_summary.values())
    overall = total_correct / total_n if total_n else 0
    summary = {**per_summary, "overall": {"n": total_n, "acc": overall}}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), 'w'), indent=2)
    json.dump(all_results, open(os.path.join(out_dir, "all_results.json"), 'w'), indent=2)
    print(f"  === TREA overall: {overall*100:.2f}% ===", flush=True)


def eval_mmau(model, processor, out_dir, batch_size=8, max_new_tokens=200, shard_idx=0, shard_total=1):
    print(f"\n[{time.strftime('%H:%M:%S')}] === MMAU ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    data = json.load(open(os.path.join(MMAU_DIR, "test_mini.json")))
    if shard_total > 1:
        data = [s for i, s in enumerate(data) if i % shard_total == shard_idx]
        print(f"  shard {shard_idx}/{shard_total}: pre-filter {len(data)} samples")
    samples = []
    for s in data:
        cat = s.get("task", s.get("category", "?"))
        if cat not in ("sound", "music", "speech"): continue
        choices = s.get("choices")
        if isinstance(choices, str):
            try: choices = json.loads(choices)
            except: continue
        if not isinstance(choices, list) or len(choices) != 4: continue
        ans = s.get("answer", "")
        if ans not in choices: continue
        audio_file = s.get("audio_file") or s.get("audio_id", "")
        ap = os.path.join(MMAU_DIR, "audio", audio_file) if not audio_file.startswith("/") else audio_file
        if not os.path.exists(ap): continue
        samples.append({"id": s.get("id", ""), "category": cat,
                        "sub_category": s.get("sub_category", ""),
                        "question": s.get("question", ""), "choices": choices,
                        "correct_idx": choices.index(ans), "audio_path": ap})
    print(f"  {len(samples)} samples", flush=True)
    # Pre-build prompts
    for s in samples:
        q_block = f"{s['question']}\nOptions:\n" + "\n".join([f"- {c}" for c in s['choices']])
        s['prompt'] = build_prompt_by_task("temporal_reasoning", q_block)
    results = []
    per_cat = defaultdict(lambda: {"correct": 0, "n": 0, "no_match": 0})
    for i in tqdm(range(0, len(samples), batch_size), desc="MMAU"):
        chunk = samples[i:i+batch_size]
        try:
            outs = run_batch(model, processor, [s['audio_path'] for s in chunk],
                              [s['prompt'] for s in chunk], max_new_tokens)
        except Exception as e:
            print(f"  ERR batch: {e}"); continue
        for s, out_text in zip(chunk, outs):
            pred_idx = parse_mcq_choice(out_text, s['choices'])
            correct = pred_idx == s['correct_idx']
            if pred_idx == -1: per_cat[s['category']]['no_match'] += 1
            elif correct: per_cat[s['category']]['correct'] += 1
            per_cat[s['category']]['n'] += 1
            results.append({**{k: v for k, v in s.items() if k != 'prompt'},
                            "pred_idx": pred_idx,
                            "pred_text": s['choices'][pred_idx] if pred_idx != -1 else "",
                            "response": out_text, "correct": correct})
    summary = {"overall": {"n": sum(v['n'] for v in per_cat.values()),
                            "acc": sum(v['correct'] for v in per_cat.values()) /
                                   max(sum(v['n'] for v in per_cat.values()), 1)}}
    for cat in ("sound", "music", "speech"):
        n = per_cat[cat]['n']
        summary[cat] = {"n": n, "acc": per_cat[cat]['correct'] / max(n, 1),
                        "no_match": per_cat[cat]['no_match']}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), 'w'), indent=2)
    json.dump(results, open(os.path.join(out_dir, "all_results.json"), 'w'), indent=2)
    print(f"  === MMAU overall: {summary['overall']['acc']*100:.2f}% ===", flush=True)


def eval_tsqa(model, processor, out_dir, batch_size=8, max_new_tokens=200):
    print(f"\n[{time.strftime('%H:%M:%S')}] === TSQA ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    from eval_tsqa import load_tsqa, DEFAULT_JSONL, DEFAULT_AUDIO_ROOT
    samples = load_tsqa(DEFAULT_JSONL, DEFAULT_AUDIO_ROOT)
    print(f"  {len(samples)} samples", flush=True)
    prepped = []
    for s in samples:
        ap = s.get('audio_path')
        if not ap or not os.path.exists(ap): continue
        choices = s.get('choices'); gt_idx = s.get('correct_idx')
        if not choices or gt_idx is None: continue
        q_block = f"{s['question']}\nOptions:\n" + "\n".join([f"- {c}" for c in choices])
        prompt = build_prompt_by_task("temporal_reasoning", q_block)
        prepped.append({"ap": ap, "choices": choices, "gt_idx": gt_idx,
                        "question": s['question'], "subtask": s.get('subtask', '?'),
                        "prompt": prompt})

    correct, n, no_match = 0, 0, 0
    by_type = defaultdict(lambda: {"correct": 0, "n": 0, "no_match": 0})
    results = []
    for i in tqdm(range(0, len(prepped), batch_size), desc="TSQA"):
        chunk = prepped[i:i+batch_size]
        try:
            outs = run_batch(model, processor, [c['ap'] for c in chunk],
                              [c['prompt'] for c in chunk], max_new_tokens)
        except Exception as e:
            print(f"  ERR batch: {e}"); continue
        for c, out_text in zip(chunk, outs):
            pred_idx = parse_mcq_choice(out_text, c['choices'])
            qt = c['subtask']
            if pred_idx == -1:
                no_match += 1; by_type[qt]['no_match'] += 1
            elif pred_idx == c['gt_idx']:
                correct += 1; by_type[qt]['correct'] += 1
            by_type[qt]['n'] += 1
            n += 1
            results.append({"question": c['question'], "gt_idx": c['gt_idx'],
                            "pred_idx": pred_idx, "raw_output": out_text,
                            "correct": pred_idx == c['gt_idx'], "question_type": qt})
    overall_acc = correct / n if n else 0
    by = {qt: {"n": v['n'], "acc": v['correct'] / max(v['n'], 1), "no_match": v['no_match']}
          for qt, v in sorted(by_type.items())}
    summary = {"overall_acc": overall_acc, "n": n, "no_match": no_match, "by_type": by}
    json.dump(results, open(os.path.join(out_dir, "tsqa_results.json"), 'w'), indent=2)
    json.dump(summary, open(os.path.join(out_dir, "tsqa_summary.json"), 'w'), indent=2)
    print(f"  === TSQA overall: {overall_acc*100:.2f}% (n={n}, no_match={no_match}) ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--output-base", default="/home1/irteam/Qwen2Audio-GRPO/eval_results/qwen3omni_sft_v4")
    p.add_argument("--benchmarks", nargs="+", default=["trea", "mmau", "cm", "unav", "tut"],
                    choices=["trea", "mmau", "cm", "unav", "tut", "tsqa"])
    p.add_argument("--shard", default="0/1")
    p.add_argument("--batch_size", type=int, default=1)
    args = p.parse_args()
    shard_idx, shard_total = map(int, args.shard.split("/"))

    os.makedirs(args.output_base, exist_ok=True)
    cfg = {
        "model_path": "/home1/irteam/.cache/huggingface/qwen3_omni_30b",
        "ckpt": args.ckpt,
        "freeze_audio_tower": True,
        "lora": True, "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
    }
    print(f"[{time.strftime('%H:%M:%S')}] Loading Qwen3-Omni SFT ckpt {args.ckpt}", flush=True)
    model, processor = load_model(cfg)
    model = model.to("cuda").eval()

    suffix = f"_shard{shard_idx}of{shard_total}" if shard_total > 1 else ""
    for bench in args.benchmarks:
        try:
            if bench == "cm":
                eval_amr_style(model, processor, CM_VAL, f"{args.output_base}/cm{suffix}.json", "CM", shard_idx, shard_total, args.batch_size)
            elif bench == "unav":
                eval_amr_style(model, processor, UNAV_VAL, f"{args.output_base}/unav{suffix}.json", "UnAV", shard_idx, shard_total, args.batch_size)
            elif bench == "tut":
                eval_amr_style(model, processor, TUT_VAL, f"{args.output_base}/tut{suffix}.json", "TUT", shard_idx, shard_total, args.batch_size)
            elif bench == "trea":
                trea_out = f"{args.output_base}/trea"
                eval_trea(model, processor, trea_out, args.batch_size, shard_idx=shard_idx, shard_total=shard_total)
            elif bench == "mmau":
                # When sharding MMAU, write per-shard summary file to avoid clobber
                mmau_out = f"{args.output_base}/mmau{suffix}" if shard_total > 1 else f"{args.output_base}/mmau"
                eval_mmau(model, processor, mmau_out, args.batch_size, shard_idx=shard_idx, shard_total=shard_total)
            elif bench == "tsqa":
                eval_tsqa(model, processor, f"{args.output_base}/tsqa", args.batch_size)
        except Exception as e:
            print(f"  [BENCH {bench}] FAILED: {e}")
            import traceback; traceback.print_exc()


if __name__ == "__main__":
    main()
