"""AF2 SFT-trained model eval on 5 benchmarks (CM, UnAV, TUT, TREA, MMAU).

Loads AF2 + SFT LoRA ckpt via our `models.model_af2.load_model`, then runs the
same benchmark suite that `eval_qwen3omni_all.py` runs.
"""
import os, sys, json, re, time, argparse, logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s",
                    datefmt="%H:%M:%S", stream=sys.stdout)

import torch
import numpy as np
import librosa
from tqdm import tqdm

sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO")
from models.model_af2 import load_model
from dataset import TASK_PREFIX, TASK_FORMAT_INSTRUCTION, FORMAT_INSTRUCTION


def build_prompt_by_task(task, Q):
    """Match SFT-time `_build_user_prompt(task, Q, format_instruction='by_task')`."""
    prefix = TASK_PREFIX.get(task, "")
    instr = TASK_FORMAT_INSTRUCTION.get(task, FORMAT_INSTRUCTION)
    parts = []
    if prefix: parts.append(prefix)
    parts.append(Q)
    if instr: parts.append(instr)
    return "\n".join(parts)

# Benchmark paths
CM_VAL   = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/cm_test_eval.json"
UNAV_VAL = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/unav100-subset/unav100-subset_reformatted.json"
TUT_VAL  = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/tutse2017/tut2017_eval.json"
TREA_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA/TREA_dataset"
TREA_AUDIO_ROOT = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA"
MMAU_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/MMAU"
SR_TARGET = 16000


# ── Parsing utils (shared with eval_qwen3omni_all) ────────────────────────────
def parse_amr(text):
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
    m = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if m: text = m.group(1)
    t = normalize(text)
    if not t: return -1
    for i, c in enumerate(choices):
        if normalize(c) == t: return i
    matches = []
    for i, c in enumerate(choices):
        nc = normalize(c)
        if nc and (nc in t or t in nc):
            matches.append((i, len(nc)))
    if matches:
        matches.sort(key=lambda x: -x[1])
        return matches[0][0]
    return -1


# ── Audio chunking (AF2 style: 12 × 10s windows) ─────────────────────────────
def af2_chunk(audio, clap_config):
    sr = SR_TARGET
    wl = int(float(clap_config["window_length"]) * sr)
    wo = int(float(clap_config["window_overlap"]) * sr)
    max_w = int(clap_config["max_num_window"])
    T = len(audio)
    if T <= wl:
        n_windows = 1; full = wl
    else:
        max_full = max_w * wl - (max_w - 1) * wo
        if T >= max_full:
            n_windows = max_w; full = max_full
        else:
            n_windows = 1 + int(np.ceil((T - wl) / float(wl - wo))) if wl != wo else 1
            full = n_windows * wl - (n_windows - 1) * wo
    if full > T:
        audio = np.concatenate([audio, np.zeros(full - T, dtype=np.float32)])
    chunks = []
    for i in range(n_windows):
        start = i * (wl - wo)
        chunks.append(audio[start:start + wl])
    return np.stack(chunks, axis=0).astype(np.float32)


def load_audio(path):
    import soundfile as sf
    audio, sr = sf.read(path)
    if audio.ndim == 2: audio = audio[:, 0]
    if sr != SR_TARGET:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SR_TARGET)
    if len(audio) < SR_TARGET:
        audio = np.concatenate((audio, np.zeros(SR_TARGET - len(audio), dtype=np.float32)))
    if audio.max() > 1 or audio.min() < -1:
        audio = audio / max(abs(audio.max()), abs(audio.min()))
    return audio.astype(np.float32)


# ── Single-sample inference ───────────────────────────────────────────────────
def run_one(model, tokenizer, clap_config, audio_path, prompt, max_new_tokens=300):
    audio = load_audio(audio_path)
    chunks = af2_chunk(audio, clap_config)
    audio_x = torch.from_numpy(chunks).unsqueeze(0).to("cuda").float()  # (1, n_win, wl)
    audio_x_mask = torch.ones(1, chunks.shape[0], device="cuda").float()

    # SFT-time text (dataset_af2._assemble_text) does NOT lowercase. Match it.
    text = f"<audio>{prompt}{tokenizer.sep_token}"
    enc = tokenizer(text, return_tensors="pt", padding="longest", truncation="only_first", max_length=512)
    lang_x = enc["input_ids"].to("cuda")
    attn = enc["attention_mask"].to("cuda")

    with torch.no_grad():
        out_ids = model.model.generate(
            audio_x=audio_x, audio_x_mask=audio_x_mask, lang_x=lang_x,
            attention_mask=attn,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=max_new_tokens,
            do_sample=False, num_beams=1,
        )
    # AF2's generate returns the new tokens only (?) — let's strip prompt anyway
    new_ids = out_ids[0]
    if new_ids.shape[0] > lang_x.shape[1]:
        new_ids = new_ids[lang_x.shape[1]:]
    text = tokenizer.decode(new_ids, skip_special_tokens=False)
    text = text.split(tokenizer.sep_token)[-1] if tokenizer.sep_token in text else text
    text = text.replace(tokenizer.eos_token or "", "").replace(tokenizer.pad_token or "", "").replace("<|endofchunk|>", "")
    return text


# ── Benchmarks ────────────────────────────────────────────────────────────────
def eval_amr_style(model, tokenizer, clap_config, val_path, out_path, name, shard_idx=0, shard_total=1):
    print(f"\n[{time.strftime('%H:%M:%S')}] === {name} ===", flush=True)
    d = json.load(open(val_path))
    ann = d['annotation'] if isinstance(d, dict) and 'annotation' in d else d
    if shard_total > 1:
        ann = [s for i, s in enumerate(ann) if i % shard_total == shard_idx]
        print(f"  shard {shard_idx}/{shard_total}: {len(ann)} samples", flush=True)
    else:
        print(f"  {len(ann)} samples", flush=True)

    results = []
    for s in tqdm(ann, desc=name):
        if not os.path.exists(s['path']):
            continue
        gt = parse_amr(s['text'])
        if gt is None:
            continue
        try:
            prompt = build_prompt_by_task("grounding", s['Q'])
            out_text = run_one(model, tokenizer, clap_config, s['path'], prompt)
            pred = parse_amr(out_text)
            results.append({
                "Q": s['Q'], "gt": list(gt),
                "pred": list(pred) if pred else None,
                "raw_output": out_text,
                "iou": iou(pred, gt),
            })
        except Exception as e:
            print(f"  ERR: {e}", flush=True)

    ious = [r['iou'] for r in results]
    metrics = {
        "mIoU": float(np.mean(ious)) if ious else 0.0,
        "n": len(ious),
        "R@0.3": float(np.mean([i >= 0.3 for i in ious])) if ious else 0,
        "R@0.5": float(np.mean([i >= 0.5 for i in ious])) if ious else 0,
        "R@0.7": float(np.mean([i >= 0.7 for i in ious])) if ious else 0,
    }
    json.dump({"metrics": metrics, "results": results}, open(out_path, 'w'), indent=2)
    print(f"  mIoU={metrics['mIoU']:.4f} R@0.5={metrics['R@0.5']:.4f}", flush=True)


def load_trea_csv(subtask):
    import csv
    csv_path = os.path.join(TREA_DIR, subtask, f"{subtask}.csv")
    samples = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            choices = [row["optionA"], row["optionB"], row["optionC"], row["optionD"]]
            ci = ord(row["correct"].strip().upper()) - ord("A")
            samples.append({
                "id": row["id"], "question": row["question"], "choices": choices,
                "correct_idx": ci, "correct_text": choices[ci],
                "audio_path": os.path.join(TREA_AUDIO_ROOT, row["audio_path"]),
            })
    return samples


def eval_trea(model, tokenizer, clap_config, out_dir):
    print(f"\n[{time.strftime('%H:%M:%S')}] === TREA ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    subtasks = ["order", "count", "duration"]
    # TREA subtask -> SFT-time task label (so prefix/instruction match exactly).
    sub_to_task = {"order": "reasoning_ordering", "count": "reasoning_counting",
                    "duration": "reasoning_duration"}
    all_results, per_summary = [], {}
    for sub in subtasks:
        ann = load_trea_csv(sub)
        correct, n, no_match = 0, 0, 0
        sub_results = []
        for s in tqdm(ann, desc=f"TREA {sub}"):
            if not os.path.exists(s['audio_path']): continue
            choices = s['choices']
            choices_str = "\n".join([f"- {c}" for c in choices])
            q_block = f"{s['question']}\nOptions:\n{choices_str}"
            prompt = build_prompt_by_task(sub_to_task[sub], q_block)
            try:
                out_text = run_one(model, tokenizer, clap_config, s['audio_path'], prompt)
                pred_idx = parse_mcq_choice(out_text, choices)
                if pred_idx == -1: no_match += 1
                elif pred_idx == s['correct_idx']: correct += 1
                n += 1
                sub_results.append({
                    "subtask": sub, "Q": s['question'],
                    "gt_idx": s['correct_idx'], "pred_idx": pred_idx,
                    "raw_output": out_text, "correct": pred_idx == s['correct_idx'],
                })
            except Exception as e:
                print(f"  ERR: {e}", flush=True)
        acc = correct / n if n else 0
        per_summary[sub] = {"n": n, "acc": acc, "no_match": no_match}
        all_results.extend(sub_results)
        json.dump(sub_results, open(os.path.join(out_dir, f"{sub}_results.json"), 'w'), indent=2)
        print(f"  [{sub}] n={n}, acc={acc:.4f}, no_match={no_match}", flush=True)
    total_n = sum(s['n'] for s in per_summary.values())
    total_correct = sum(int(s['acc'] * s['n']) for s in per_summary.values())
    overall = total_correct / total_n if total_n else 0
    summary = {**per_summary, "overall": {"n": total_n, "acc": overall}}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), 'w'), indent=2)
    json.dump(all_results, open(os.path.join(out_dir, "all_results.json"), 'w'), indent=2)
    print(f"  === TREA overall: {overall*100:.2f}% ===", flush=True)


def eval_mmau(model, tokenizer, clap_config, out_dir):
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
        q_block = f"{s['question']}\nOptions:\n{choices_str}"
        prompt = build_prompt_by_task("temporal_reasoning", q_block)
        try:
            out_text = run_one(model, tokenizer, clap_config, s['audio_path'], prompt)
            pred_idx = parse_mcq_choice(out_text, s['choices'])
            correct = pred_idx == s['correct_idx']
            if pred_idx == -1: per_cat[s['category']]['no_match'] += 1
            elif correct: per_cat[s['category']]['correct'] += 1
            per_cat[s['category']]['n'] += 1
            results.append({**s, "pred_idx": pred_idx,
                            "pred_text": s['choices'][pred_idx] if pred_idx != -1 else "",
                            "response": out_text, "correct": correct})
        except Exception as e:
            print(f"  ERR: {e}", flush=True)
    summary = {"overall": {"n": sum(v['n'] for v in per_cat.values()),
                            "acc": sum(v['correct'] for v in per_cat.values()) /
                                   max(sum(v['n'] for v in per_cat.values()), 1)}}
    for cat in ("sound", "music", "speech"):
        n = per_cat[cat]['n']
        summary[cat] = {"n": n, "acc": per_cat[cat]['correct'] / max(n, 1),
                        "no_match": per_cat[cat]['no_match']}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), 'w'), indent=2)
    json.dump(results, open(os.path.join(out_dir, "all_results.json"), 'w'), indent=2)
    print(f"  === MMAU overall: {summary['overall']['acc']*100:.2f}% "
          f"(sound {summary['sound']['acc']*100:.1f} music {summary['music']['acc']*100:.1f} "
          f"speech {summary['speech']['acc']*100:.1f}) ===", flush=True)


def eval_tsqa(model, tokenizer, clap_config, out_dir):
    print(f"\n[{time.strftime('%H:%M:%S')}] === TSQA ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    from eval_tsqa import load_tsqa, DEFAULT_JSONL, DEFAULT_AUDIO_ROOT
    samples = load_tsqa(DEFAULT_JSONL, DEFAULT_AUDIO_ROOT)
    print(f"  {len(samples)} samples", flush=True)
    correct, n, no_match = 0, 0, 0
    by_type = defaultdict(lambda: {"correct": 0, "n": 0, "no_match": 0})
    results = []
    for s in tqdm(samples, desc="TSQA"):
        if not os.path.exists(s['audio_path']): continue
        choices = s['choices']
        gt_idx = s['correct_idx']
        qt = s.get('subtask', '?')
        choices_str = "\n".join([f"- {c}" for c in choices])
        q_block = f"{s['question']}\nOptions:\n{choices_str}"
        prompt = build_prompt_by_task("temporal_reasoning", q_block)
        try:
            out_text = run_one(model, tokenizer, clap_config, s['audio_path'], prompt)
            pred_idx = parse_mcq_choice(out_text, choices)
            if pred_idx == -1:
                no_match += 1; by_type[qt]['no_match'] += 1
            elif pred_idx == gt_idx:
                correct += 1; by_type[qt]['correct'] += 1
            by_type[qt]['n'] += 1
            n += 1
            results.append({
                "question": s['question'], "gt_idx": gt_idx, "pred_idx": pred_idx,
                "raw_output": out_text, "correct": pred_idx == gt_idx,
                "question_type": qt,
            })
        except Exception as e:
            print(f"  ERR: {e}", flush=True)
    overall_acc = correct / n if n else 0
    by = {qt: {"n": v['n'], "acc": v['correct'] / max(v['n'], 1), "no_match": v['no_match']}
          for qt, v in sorted(by_type.items())}
    summary = {"overall_acc": overall_acc, "n": n, "no_match": no_match, "by_type": by}
    json.dump(results, open(os.path.join(out_dir, "tsqa_results.json"), 'w'), indent=2)
    json.dump(summary, open(os.path.join(out_dir, "tsqa_summary.json"), 'w'), indent=2)
    print(f"  === TSQA overall: {overall_acc*100:.2f}% (n={n}, no_match={no_match}) ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to SFT checkpoint (full state_dict)")
    parser.add_argument("--output-base", default="/home1/irteam/Qwen2Audio-GRPO/eval_results/baseline_af2_sft_v4")
    parser.add_argument("--benchmarks", nargs="+",
                        default=["trea", "mmau", "cm", "unav", "tut"],
                        choices=["trea", "mmau", "cm", "unav", "tut", "tsqa"])
    parser.add_argument("--shard", type=str, default="0/1")
    args = parser.parse_args()
    shard_idx, shard_total = map(int, args.shard.split("/"))

    os.makedirs(args.output_base, exist_ok=True)

    print(f"[{time.strftime('%H:%M:%S')}] Loading AF2 SFT ckpt: {args.ckpt}", flush=True)
    cfg = {
        "model_path": "/home1/irteam/.cache/huggingface/audio-flamingo-2",
        "ckpt": args.ckpt,
        "lora": True, "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
    }
    model, processor = load_model(cfg)
    model = model.to("cuda").eval()
    tokenizer = processor.tokenizer
    clap_config = processor.clap_config
    print(f"  loaded. GPU mem: {torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    suffix = f"_shard{shard_idx}of{shard_total}" if shard_total > 1 else ""
    for bench in args.benchmarks:
        try:
            if bench == "cm":
                eval_amr_style(model, tokenizer, clap_config, CM_VAL, f"{args.output_base}/cm{suffix}.json", "CM", shard_idx, shard_total)
            elif bench == "unav":
                eval_amr_style(model, tokenizer, clap_config, UNAV_VAL, f"{args.output_base}/unav{suffix}.json", "UnAV", shard_idx, shard_total)
            elif bench == "tut":
                eval_amr_style(model, tokenizer, clap_config, TUT_VAL, f"{args.output_base}/tut{suffix}.json", "TUT", shard_idx, shard_total)
            elif bench == "trea":
                eval_trea(model, tokenizer, clap_config, f"{args.output_base}/trea")
            elif bench == "mmau":
                eval_mmau(model, tokenizer, clap_config, f"{args.output_base}/mmau")
            elif bench == "tsqa":
                eval_tsqa(model, tokenizer, clap_config, f"{args.output_base}/tsqa")
        except Exception as e:
            print(f"  [BENCH {bench}] FAILED: {e}", flush=True)
            import traceback; traceback.print_exc()


if __name__ == "__main__":
    main()
