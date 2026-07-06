"""Qwen3-Omni-30B baseline eval on 5 benchmarks (CM, UnAV, TUT, TREA, MMAU).

Loads model once, sequentially evaluates each benchmark.
Output: eval_results/baseline_qwen3omni/<benchmark>{.json|/summary.json}
"""
import os, sys, time, json, re, argparse
import torch, librosa, numpy as np
from tqdm import tqdm
from collections import defaultdict
sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO')

from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

MODEL_PATH = "/home1/irteam/.cache/huggingface/qwen3_omni_30b"
TARGET_SR  = 24000

# Benchmark val paths
CM_VAL   = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/cm_test_eval.json"
UNAV_VAL = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/unav100-subset/unav100-subset_reformatted.json"
TUT_VAL  = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/tutse2017/tut2017_eval.json"
TREA_TEST_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA"
MMAU_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/MMAU"

OUT_BASE = "/home1/irteam/Qwen2Audio-GRPO/eval_results/baseline_qwen3omni"


# ── Parsing utils ─────────────────────────────────────────────────────
def parse_amr(text):
    """Extract (start, end) from 'X to Y' or '<answer>X to Y</answer>'."""
    m = re.search(r'<answer>\s*([\d.]+)\s*to\s*([\d.]+)\s*</answer>', text)
    if m:
        try: return float(m.group(1)), float(m.group(2))
        except: pass
    m = re.search(r'([\d.]+)\s*to\s*([\d.]+)', text)
    if m:
        try: return float(m.group(1)), float(m.group(2))
        except: pass
    m = re.search(r'(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*seconds?', text)
    if m:
        try: return float(m.group(1)), float(m.group(2))
        except: pass
    return None


def iou(pred, gt):
    if pred is None: return 0.0
    ps, pe = pred; gs, ge = gt
    inter = max(0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0.0


def normalize(s):
    return re.sub(r'[^a-z0-9]+', ' ', (s or '').lower()).strip()


def parse_mcq_choice(text, choices):
    """Find which choice the model picked. Returns idx or -1 if no match."""
    m = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if m:
        text = m.group(1)
    t = normalize(text)
    if not t: return -1
    # exact match first
    for i, c in enumerate(choices):
        if normalize(c) == t: return i
    # contains - prefer longer choice
    matches = []
    for i, c in enumerate(choices):
        nc = normalize(c)
        if nc and (nc in t or t in nc):
            matches.append((i, len(nc)))
    if matches:
        matches.sort(key=lambda x: -x[1])
        return matches[0][0]
    return -1


# ── Inference helper ──────────────────────────────────────────────────
def run_one(model, processor, audio_path, prompt, max_new_tokens=300):
    """Run single sample inference, returns generated text."""
    return run_batch(model, processor, [audio_path], [prompt], max_new_tokens)[0]


def run_batch(model, processor, audio_paths, prompts, max_new_tokens=300):
    """Run batched inference. Returns list of generated texts (one per input)."""
    audios = [librosa.load(p, sr=TARGET_SR)[0] for p in audio_paths]
    messages_list = [
        [{"role": "user", "content": [
            {"type": "audio", "audio": p},
            {"type": "text", "text": t},
        ]}]
        for p, t in zip(audio_paths, prompts)
    ]
    texts = [processor.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages_list]
    # Left-pad for generation
    processor.tokenizer.padding_side = "left"
    inputs = processor(text=texts, audio=audios, return_tensors="pt", padding=True)
    processor.tokenizer.padding_side = "right"

    moved = {}
    for k, v in inputs.items():
        if hasattr(v, 'to'):
            v = v.to(model.device)
            if v.is_floating_point():
                v = v.to(torch.bfloat16)
            moved[k] = v
        else:
            moved[k] = v
    inputs = moved
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                              do_sample=False, return_audio=False)
    out_ids = out[0] if isinstance(out, tuple) else out
    input_len = inputs['input_ids'].shape[1]
    decoded = processor.batch_decode(out_ids[:, input_len:], skip_special_tokens=True)
    return decoded


# ── Benchmark: AMR-style (CM, UnAV, TUT) ───────────────────────────────
def eval_amr_style(model, processor, val_path, out_path, name, shard_idx=0, shard_total=1, batch_size=4):
    print(f"\n[{time.strftime('%H:%M:%S')}] === {name} ===", flush=True)
    d = json.load(open(val_path))
    ann = d['annotation'] if isinstance(d, dict) and 'annotation' in d else d
    if shard_total > 1:
        ann = [s for i, s in enumerate(ann) if i % shard_total == shard_idx]
        print(f"  shard {shard_idx}/{shard_total}: {len(ann)} samples (batch={batch_size})", flush=True)
    else:
        print(f"  {len(ann)} samples (batch={batch_size})", flush=True)

    # Pre-filter: keep only items with valid paths and parseable GT
    filtered = []
    for s in ann:
        if not os.path.exists(s['path']):
            continue
        gt = parse_amr(s['text'])
        if gt is None:
            continue
        filtered.append((s, gt))

    results = []
    pbar = tqdm(total=len(filtered), desc=name)
    for i in range(0, len(filtered), batch_size):
        batch = filtered[i:i + batch_size]
        paths = [b[0]['path'] for b in batch]
        prompts = [b[0]['Q'] + " Output the time span in <answer>start to end</answer> in seconds." for b in batch]
        try:
            outs = run_batch(model, processor, paths, prompts)
        except Exception as e:
            print(f"  BATCH ERR (size={len(batch)}): {e}; falling back to single-sample", flush=True)
            outs = []
            for p, pr in zip(paths, prompts):
                try:
                    outs.append(run_one(model, processor, p, pr))
                except Exception as e2:
                    print(f"  ERR: {e2}", flush=True)
                    outs.append("")
        for (s, gt), out_text in zip(batch, outs):
            pred = parse_amr(out_text)
            results.append({
                "Q": s['Q'], "gt": list(gt),
                "pred": list(pred) if pred else None,
                "raw_output": out_text,
                "iou": iou(pred, gt),
            })
        pbar.update(len(batch))
    pbar.close()

    ious = [r['iou'] for r in results]
    metrics = {
        "mIoU": float(np.mean(ious)) if ious else 0.0,
        "n": len(ious),
        "R@0.3": float(np.mean([i >= 0.3 for i in ious])) if ious else 0,
        "R@0.5": float(np.mean([i >= 0.5 for i in ious])) if ious else 0,
        "R@0.7": float(np.mean([i >= 0.7 for i in ious])) if ious else 0,
    }
    json.dump({"metrics": metrics, "results": results}, open(out_path, 'w'), indent=2)
    print(f"  mIoU={metrics['mIoU']:.4f}, R@0.3={metrics['R@0.3']:.4f}, R@0.5={metrics['R@0.5']:.4f}", flush=True)


# ── Benchmark: TREA ───────────────────────────────────────────────────
def eval_trea(model, processor, out_dir):
    print(f"\n[{time.strftime('%H:%M:%S')}] === TREA ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    from eval_trea import load_trea
    subtasks = ["order", "count", "duration"]
    all_results, per_subtask_summary = [], {}
    for sub in subtasks:
        try:
            ann = load_trea(sub)
        except Exception as e:
            print(f"  WARN: load_trea({sub}) failed: {e}", flush=True)
            continue
        correct, n, no_match = 0, 0, 0
        sub_results = []
        for s in tqdm(ann, desc=f"TREA {sub}"):
            audio_path = s.get('audio_path')
            if not audio_path or not os.path.exists(audio_path):
                continue
            choices = s.get('choices')
            if not choices: continue
            gt_idx = s.get('correct_idx')
            if gt_idx is None: continue
            q = s.get('question', '')
            choices_str = "\n".join([f"- {c}" for c in choices])
            prompt = (f"{q}\nOptions:\n{choices_str}\n"
                      f"Choose the most appropriate answer. Output ONLY the chosen text in <answer>...</answer>.")
            try:
                out_text = run_one(model, processor, audio_path, prompt)
                pred_idx = parse_mcq_choice(out_text, choices)
                if pred_idx == -1: no_match += 1
                else:
                    if pred_idx == gt_idx: correct += 1
                n += 1
                sub_results.append({
                    "subtask": sub, "Q": q, "gt_idx": gt_idx, "pred_idx": pred_idx,
                    "raw_output": out_text, "correct": pred_idx == gt_idx,
                })
            except Exception as e:
                print(f"  ERR: {e}", flush=True)
        acc = correct / n if n > 0 else 0.0
        per_subtask_summary[sub] = {"n": n, "acc": acc, "no_match": no_match}
        all_results.extend(sub_results)
        json.dump(sub_results, open(os.path.join(out_dir, f"{sub}_results.json"), 'w'), indent=2)
        print(f"  [{sub}] n={n}, acc={acc:.4f}, no_match={no_match}", flush=True)

    total_n = sum(s['n'] for s in per_subtask_summary.values())
    total_correct = sum(int(s['acc'] * s['n']) for s in per_subtask_summary.values())
    overall_acc = total_correct / total_n if total_n > 0 else 0.0
    summary = {**per_subtask_summary, "overall": {"n": total_n, "acc": overall_acc}}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), 'w'), indent=2)
    json.dump(all_results, open(os.path.join(out_dir, "all_results.json"), 'w'), indent=2)
    print(f"  === TREA overall: {overall_acc*100:.2f}% ===", flush=True)


# ── Benchmark: MMAU ───────────────────────────────────────────────────
def eval_mmau(model, processor, out_dir):
    print(f"\n[{time.strftime('%H:%M:%S')}] === MMAU ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    data = json.load(open(os.path.join(MMAU_DIR, "test_mini.json")))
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
        samples.append({
            "id": s.get("id", ""), "category": cat,
            "sub_category": s.get("sub_category", ""),
            "question": s.get("question", ""), "choices": choices,
            "correct_idx": choices.index(ans), "audio_path": ap,
        })
    print(f"  {len(samples)} samples", flush=True)

    results = []
    per_cat = defaultdict(lambda: {"correct": 0, "n": 0, "no_match": 0})
    for s in tqdm(samples, desc="MMAU"):
        choices_str = "\n".join([f"- {c}" for c in s['choices']])
        prompt = (f"{s['question']}\nOptions:\n{choices_str}\n"
                  f"Choose the most appropriate answer. Output ONLY the chosen text in <answer>...</answer>.")
        try:
            out_text = run_one(model, processor, s['audio_path'], prompt)
            pred_idx = parse_mcq_choice(out_text, s['choices'])
            correct = pred_idx == s['correct_idx']
            if pred_idx == -1:
                per_cat[s['category']]['no_match'] += 1
            elif correct:
                per_cat[s['category']]['correct'] += 1
            per_cat[s['category']]['n'] += 1
            results.append({
                **s, "pred_idx": pred_idx,
                "pred_text": s['choices'][pred_idx] if pred_idx != -1 else "",
                "response": out_text, "correct": correct,
            })
        except Exception as e:
            print(f"  ERR: {e}", flush=True)

    summary = {
        "overall": {"n": sum(v['n'] for v in per_cat.values()),
                    "acc": sum(v['correct'] for v in per_cat.values()) /
                           max(sum(v['n'] for v in per_cat.values()), 1)},
    }
    for cat in ("sound", "music", "speech"):
        n = per_cat[cat]['n']
        summary[cat] = {"n": n, "acc": per_cat[cat]['correct'] / max(n, 1),
                        "no_match": per_cat[cat]['no_match']}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), 'w'), indent=2)
    json.dump(results, open(os.path.join(out_dir, "all_results.json"), 'w'), indent=2)
    print(f"  === MMAU overall: {summary['overall']['acc']*100:.2f}% "
          f"(sound {summary['sound']['acc']*100:.1f}, "
          f"music {summary['music']['acc']*100:.1f}, "
          f"speech {summary['speech']['acc']*100:.1f}) ===", flush=True)


# ── Benchmark: TSQA ───────────────────────────────────────────────────
def eval_tsqa(model, processor, out_dir):
    print(f"\n[{time.strftime('%H:%M:%S')}] === TSQA ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    from eval_tsqa import load_tsqa, DEFAULT_JSONL, DEFAULT_AUDIO_ROOT
    samples = load_tsqa(DEFAULT_JSONL, DEFAULT_AUDIO_ROOT)
    print(f"  {len(samples)} samples", flush=True)
    correct, n, no_match = 0, 0, 0
    by_type = defaultdict(lambda: {"correct": 0, "n": 0, "no_match": 0})
    results = []
    for s in tqdm(samples, desc="TSQA"):
        audio_path = s.get('audio_path')
        if not audio_path or not os.path.exists(audio_path):
            continue
        choices = s.get('choices')
        if not choices: continue
        gt_idx = s.get('correct_idx')
        if gt_idx is None: continue
        q = s.get('question', '')
        qt = s.get('subtask', '?')
        choices_str = "\n".join([f"- {c}" for c in choices])
        prompt = (f"{q}\nOptions:\n{choices_str}\n"
                  f"Choose the most appropriate answer. Output ONLY the chosen text in <answer>...</answer>.")
        try:
            out_text = run_one(model, processor, audio_path, prompt)
            pred_idx = parse_mcq_choice(out_text, choices)
            if pred_idx == -1:
                no_match += 1
                by_type[qt]['no_match'] += 1
            elif pred_idx == gt_idx:
                correct += 1
                by_type[qt]['correct'] += 1
            by_type[qt]['n'] += 1
            n += 1
            results.append({
                "question": q, "gt_idx": gt_idx, "pred_idx": pred_idx,
                "raw_output": out_text, "correct": pred_idx == gt_idx,
                "question_type": qt,
            })
        except Exception as e:
            print(f"  ERR: {e}", flush=True)

    overall_acc = correct / n if n > 0 else 0.0
    by = {}
    for qt, v in sorted(by_type.items()):
        by[qt] = {"n": v['n'], "acc": v['correct'] / max(v['n'], 1), "no_match": v['no_match']}
    summary = {"overall_acc": overall_acc, "n": n, "no_match": no_match, "by_type": by}
    json.dump(results, open(os.path.join(out_dir, "tsqa_results.json"), 'w'), indent=2)
    json.dump(summary, open(os.path.join(out_dir, "tsqa_summary.json"), 'w'), indent=2)
    print(f"  === TSQA overall: {overall_acc*100:.2f}% (n={n}, no_match={no_match}) ===", flush=True)


# ── Main ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+",
                        default=["cm", "unav", "tut", "trea", "mmau"],
                        choices=["cm", "unav", "tut", "trea", "mmau", "tsqa"])
    parser.add_argument("--shard", type=str, default="0/1",
                        help="Shard spec like '0/2' (zero-indexed). Only applies to AMR-style benches.")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for AMR-style benches.")
    args = parser.parse_args()
    shard_idx, shard_total = map(int, args.shard.split("/"))

    os.makedirs(OUT_BASE, exist_ok=True)

    print(f"[{time.strftime('%H:%M:%S')}] Loading Qwen3-Omni-30B... (shard {shard_idx}/{shard_total})", flush=True)
    t0 = time.time()
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto"
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)
    model.eval()
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    # When sharding, also shard the output filenames
    suffix = f"_shard{shard_idx}of{shard_total}" if shard_total > 1 else ""
    bs = args.batch_size
    for bench in args.benchmarks:
        try:
            if bench == "cm":
                eval_amr_style(model, processor, CM_VAL, f"{OUT_BASE}/cm{suffix}.json", "CM", shard_idx, shard_total, bs)
            elif bench == "unav":
                eval_amr_style(model, processor, UNAV_VAL, f"{OUT_BASE}/unav{suffix}.json", "UnAV", shard_idx, shard_total, bs)
            elif bench == "tut":
                eval_amr_style(model, processor, TUT_VAL, f"{OUT_BASE}/tut{suffix}.json", "TUT", shard_idx, shard_total, bs)
            elif bench == "trea":
                eval_trea(model, processor, f"{OUT_BASE}/trea")
            elif bench == "mmau":
                eval_mmau(model, processor, f"{OUT_BASE}/mmau")
            elif bench == "tsqa":
                eval_tsqa(model, processor, f"{OUT_BASE}/tsqa")
        except Exception as e:
            print(f"  [BENCH {bench}] FAILED: {e}", flush=True)
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
