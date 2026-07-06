"""Qwen2.5-Omni-7B baseline eval on TREA.

Output: eval_results/baseline_qwen25omni/trea/
"""
import os, sys, time, json, argparse
from collections import defaultdict
import torch, librosa
from tqdm import tqdm
sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO')

from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from eval_qwen3omni_all import parse_mcq_choice
from eval_trea import load_trea

MODEL_PATH = "/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2.5-Omni-7B/snapshots/ae9e1690543ffd5c0221dc27f79834d0294cba00"
TARGET_SR = 16000
OUT_DIR = "/home1/irteam/Qwen2Audio-GRPO/eval_results/baseline_qwen25omni/trea"


def run_one(model, processor, audio_path, prompt, max_new_tokens=300):
    audio, _ = librosa.load(audio_path, sr=TARGET_SR)
    messages = [{"role": "user", "content": [
        {"type": "audio", "audio": audio_path},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[text], audio=[audio], return_tensors="pt", padding=True)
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
        out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                  do_sample=False, return_audio=False)
    input_len = inputs['input_ids'].shape[1]
    return processor.batch_decode(out_ids[:, input_len:], skip_special_tokens=True)[0]


def eval_trea(model, processor, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    subtasks = ["order", "count", "duration"]
    all_results, per_summary = [], {}
    for sub in subtasks:
        ann = load_trea(sub)
        correct, n, no_match = 0, 0, 0
        sub_results = []
        for s in tqdm(ann, desc=f"TREA {sub}"):
            ap = s.get('audio_path')
            if not ap or not os.path.exists(ap):
                continue
            choices = s['choices']
            choices_str = "\n".join([f"- {c}" for c in choices])
            prompt = (f"{s['question']}\nOptions:\n{choices_str}\n"
                      f"Choose the most appropriate answer. Output ONLY the chosen text in <answer>...</answer>.")
            try:
                out_text = run_one(model, processor, ap, prompt)
                pred_idx = parse_mcq_choice(out_text, choices)
                if pred_idx == -1:
                    no_match += 1
                elif pred_idx == s['correct_idx']:
                    correct += 1
                n += 1
                sub_results.append({
                    "subtask": sub, "Q": s['question'],
                    "gt_idx": s['correct_idx'], "pred_idx": pred_idx,
                    "raw_output": out_text, "correct": pred_idx == s['correct_idx'],
                })
            except Exception as e:
                print(f"  ERR: {e}", flush=True)
        acc = correct / n if n > 0 else 0.0
        per_summary[sub] = {"n": n, "acc": acc, "no_match": no_match}
        all_results.extend(sub_results)
        json.dump(sub_results, open(os.path.join(out_dir, f"{sub}_results.json"), 'w'), indent=2)
        print(f"  [{sub}] n={n}, acc={acc:.4f}, no_match={no_match}", flush=True)

    total_n = sum(s['n'] for s in per_summary.values())
    total_correct = sum(int(s['acc'] * s['n']) for s in per_summary.values())
    overall = total_correct / total_n if total_n > 0 else 0.0
    summary = {**per_summary, "overall": {"n": total_n, "acc": overall}}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), 'w'), indent=2)
    json.dump(all_results, open(os.path.join(out_dir, "all_results.json"), 'w'), indent=2)
    print(f"  === Qwen2.5-Omni TREA overall: {overall*100:.2f}% ===", flush=True)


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
        ap = s.get('audio_path')
        if not ap or not os.path.exists(ap):
            continue
        choices = s['choices']
        gt_idx = s['correct_idx']
        qt = s.get('subtask', '?')
        choices_str = "\n".join([f"- {c}" for c in choices])
        prompt = (f"{s['question']}\nOptions:\n{choices_str}\n"
                  f"Choose the most appropriate answer. Output ONLY the chosen text in <answer>...</answer>.")
        try:
            out_text = run_one(model, processor, ap, prompt)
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

    overall_acc = correct / n if n > 0 else 0.0
    by = {qt: {"n": v['n'], "acc": v['correct'] / max(v['n'], 1), "no_match": v['no_match']}
          for qt, v in sorted(by_type.items())}
    summary = {"overall_acc": overall_acc, "n": n, "no_match": no_match, "by_type": by}
    json.dump(results, open(os.path.join(out_dir, "tsqa_results.json"), 'w'), indent=2)
    json.dump(summary, open(os.path.join(out_dir, "tsqa_summary.json"), 'w'), indent=2)
    print(f"  === Qwen2.5-Omni TSQA overall: {overall_acc*100:.2f}% (n={n}, no_match={no_match}) ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsqa", action="store_true",
                        help="Run TSQA instead of TREA (output -> OUT_DIR/../tsqa).")
    args = parser.parse_args()

    print(f"[{time.strftime('%H:%M:%S')}] Loading Qwen2.5-Omni-7B...", flush=True)
    t0 = time.time()
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto",
    )
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)
    model.eval()
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    if args.tsqa:
        tsqa_out = os.path.join(os.path.dirname(OUT_DIR), "tsqa")
        eval_tsqa(model, processor, tsqa_out)
    else:
        eval_trea(model, processor, OUT_DIR)


if __name__ == "__main__":
    main()
