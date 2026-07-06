"""
Evaluate CASTELLA (audio moment retrieval, multi-window) with best-match IoU.

CASTELLA test record:
    {"qid","query","duration","vid","relevant_windows":[[s,e],...]}
A single query may have MULTIPLE ground-truth windows (the queried sound occurs
at several moments). The v4 model emits a SINGLE span, so we score with
best-match IoU: IoU(pred, argmax_g IoU(pred, g)) over the GT windows. This is
the same mIoU / R@k style used for UnAV / TUT / TREA, and is fair to a
single-span model (not penalized for failing to enumerate every window).

Sharded multi-GPU usage (one process per GPU, then merge):
    for i in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$i python eval_castella.py \
        --model_path Tuned/Qwen2-Audio_sft_paper_final_rat_v4 \
        --ckpt Tuned/grpo_paper_final_rat_v4_jaccard/202605242132/checkpoint_0.pth \
        --output Eval/castella_v4_jaccard/shard$i.json \
        --shard $i --num_shards 4 &
    done; wait
    python eval_castella.py --merge \
        --merge_inputs Eval/castella_v4_jaccard/shard*.json \
        --merge_output Eval/castella_v4_jaccard/metrics.json
"""

import argparse, glob, json, os, re, sys
import numpy as np
import soundfile as sf
import librosa
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_JSONL = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/castella_download/castella_test_release.jsonl"
DEFAULT_AUDIO = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/castella_download/download/audio"
MODEL_PATH = "/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
SAMPLE_RATE = 16000
WINDOW_SEC  = 30

FORMAT_INSTRUCTION = (
    " First, describe the acoustic characteristics of the target sound in <think></think> tags. "
    "Then provide the answer in <answer>start to end</answer> format."
)


# ── Audio helpers (identical to eval_amr.py) ───────────────────────────────────

def load_audio(path):
    audio, sr = sf.read(path)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    if len(audio.shape) == 2:
        audio = audio[:, 0]
    if len(audio) < SAMPLE_RATE:
        audio = np.concatenate((audio, np.zeros(SAMPLE_RATE - len(audio))))
    return audio.astype(np.float32)


def chunk_audio(wav):
    chunk_size = SAMPLE_RATE * WINDOW_SEC
    n_chunks = max(1, (len(wav) + chunk_size - 1) // chunk_size)
    chunks = []
    for i in range(n_chunks):
        chunk = wav[i * chunk_size : (i + 1) * chunk_size]
        if len(chunk) < SAMPLE_RATE:
            chunk = np.concatenate((chunk, np.zeros(SAMPLE_RATE - len(chunk), dtype=np.float32)))
        chunks.append(chunk)
    return chunks


def compute_audio_tokens(feature_extractor, chunk):
    feat = feature_extractor(
        chunk, sampling_rate=SAMPLE_RATE, return_tensors="np",
        return_attention_mask=True, padding="max_length",
    )
    mel_len = int(feat["attention_mask"].sum())
    input_length = (mel_len - 1) // 2 + 1
    return (input_length - 2) // 2 + 1


def prepare_batch_inputs(processor, batch_chunks, batch_prompts, device):
    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer
    audio_token = processor.audio_token

    all_audio_chunks, n_chunks_list, chat_texts = [], [], []
    for chunks, prompt_text in zip(batch_chunks, batch_prompts):
        total_tokens = sum(compute_audio_tokens(feature_extractor, c) for c in chunks)
        all_audio_chunks.extend(chunks)
        n_chunks_list.append(len(chunks))
        expanded_audio = audio_token * total_tokens
        chat_texts.append(
            f"<|im_start|>system\nYou are an audio analysis expert.<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Audio 1: <|audio_bos|>{expanded_audio}<|audio_eos|>\n"
            f"{prompt_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    audio_inputs = feature_extractor(
        all_audio_chunks, sampling_rate=SAMPLE_RATE, return_tensors="pt",
        return_attention_mask=True, padding="max_length",
    )
    tokenizer.padding_side = "left"
    text_inputs = tokenizer(chat_texts, return_tensors="pt", padding=True)
    tokenizer.padding_side = "right"

    return {
        "input_ids":              text_inputs["input_ids"].to(device),
        "attention_mask":         text_inputs["attention_mask"].to(device),
        "input_features":         audio_inputs["input_features"].to(device),
        "feature_attention_mask": audio_inputs["attention_mask"].to(device),
        "n_chunks":               n_chunks_list,
    }


# ── Parsing & scoring ──────────────────────────────────────────────────────────

def parse_answer(text):
    def to_float(s):
        return float(s.rstrip('.'))
    m = re.search(r'<answer>\s*([\d.]+)\s*to\s*([\d.]+)\s*</answer>', text)
    if m:
        try: return to_float(m.group(1)), to_float(m.group(2))
        except ValueError: pass
    m = re.search(r'([\d.]+)\s*to\s*([\d.]+)', text)
    if m:
        try: return to_float(m.group(1)), to_float(m.group(2))
        except ValueError: pass
    m = re.search(r'(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*seconds?', text)
    if m:
        try: return to_float(m.group(1)), to_float(m.group(2))
        except ValueError: pass
    return None


def iou(pred, gt):
    ps, pe = pred
    gs, ge = gt
    if pe < ps:            # model sometimes emits reversed span
        ps, pe = pe, ps
    inter = max(0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0.0


def best_iou(pred, windows):
    """Best-match IoU: pred span vs the GT window it overlaps most."""
    if pred is None or not windows:
        return 0.0
    return max(iou(pred, w) for w in windows)


def get_preds(r):
    """All predicted spans for a result: seg_preds (sliding) or single pred (full)."""
    if "seg_preds" in r:
        return [tuple(p) for p in r["seg_preds"]]
    return [tuple(r["pred"])] if r.get("pred") else []


def recall_precision(results, thresholds=(0.3, 0.5, 0.7)):
    """Multi-window recall/precision.
      recall  = fraction of GT windows that have >=1 pred matching at IoU>=t
      precision = fraction of preds that match >=1 GT window at IoU>=t
    recall_micro pools all windows; recall_macro averages per-query coverage."""
    out = {}
    for level, fn in [("", lambda r: True),
                      ("_single", lambda r: r["n_windows"] == 1),
                      ("_multi",  lambda r: r["n_windows"] >= 2)]:
        rows = [r for r in results if fn(r)]
        for t in thresholds:
            tot_w = hit_w = tot_p = hit_p = 0
            perq = []
            for r in rows:
                preds = get_preds(r); wins = r["windows"]
                tot_w += len(wins); tot_p += len(preds)
                wh = sum(1 for w in wins if any(iou(p, w) >= t for p in preds))
                hit_w += wh
                perq.append(wh / len(wins) if wins else 0.0)
                hit_p += sum(1 for p in preds if any(iou(p, w) >= t for w in wins))
            if rows:
                out[f"recall_micro@{t}{level}"] = hit_w / tot_w if tot_w else 0.0
                out[f"recall_macro@{t}{level}"] = float(np.mean(perq)) if perq else 0.0
                out[f"precision@{t}{level}"]    = hit_p / tot_p if tot_p else 0.0
    return out


def print_recall(m):
    print("  -- window-level recall / precision --")
    for t in [0.3, 0.5, 0.7]:
        print(f"  @IoU{t}: recall_micro={m.get(f'recall_micro@{t}',0):.3f}  "
              f"recall_macro={m.get(f'recall_macro@{t}',0):.3f}  "
              f"precision={m.get(f'precision@{t}',0):.3f}")
    for lv in ["single", "multi"]:
        if f"recall_micro@0.5_{lv}" in m:
            print(f"    [{lv:6s} @0.5] recall_micro={m[f'recall_micro@0.5_{lv}']:.3f}  "
                  f"recall_macro={m[f'recall_macro@0.5_{lv}']:.3f}  "
                  f"precision={m[f'precision@0.5_{lv}']:.3f}")


def compute_metrics(results):
    ious = [r["iou"] for r in results]
    n = len(ious)
    metrics = {"mIoU": float(np.mean(ious)) if n else 0.0, "n": n}
    for t in [0.3, 0.5, 0.7]:
        metrics[f"R@{t}"] = float(np.mean([i >= t for i in ious])) if n else 0.0
    # breakdown by single- vs multi-window
    for level, pred_fn in [("single", lambda r: r["n_windows"] == 1),
                           ("multi",  lambda r: r["n_windows"] >= 2)]:
        sub = [r["iou"] for r in results if pred_fn(r)]
        if sub:
            metrics[f"mIoU_{level}"] = float(np.mean(sub))
            metrics[f"n_{level}"] = len(sub)
            for t in [0.3, 0.5, 0.7]:
                metrics[f"R@{t}_{level}"] = float(np.mean([i >= t for i in sub]))
    metrics["parse_fail"] = sum(1 for r in results if r["pred"] is None)
    metrics.update(recall_precision(results))
    return metrics


def print_metrics(metrics):
    print(f"\n{'='*60}")
    print(f"CASTELLA Results  (n={metrics['n']}, parse_fail={metrics.get('parse_fail',0)})")
    print(f"{'='*60}")
    print(f"  mIoU   : {metrics['mIoU']:.4f}")
    for t in [0.3, 0.5, 0.7]:
        print(f"  R@{t}   : {metrics[f'R@{t}']:.4f}")
    print()
    for level in ["single", "multi"]:
        if f"mIoU_{level}" in metrics:
            print(f"  [{level:6s} n={metrics[f'n_{level}']:4d}] mIoU={metrics[f'mIoU_{level}']:.4f}  "
                  f"R@0.3={metrics[f'R@0.3_{level}']:.4f}  "
                  f"R@0.5={metrics[f'R@0.5_{level}']:.4f}  "
                  f"R@0.7={metrics[f'R@0.7_{level}']:.4f}")
    print()
    print_recall(metrics)
    print(f"{'='*60}\n")


# ── Data ────────────────────────────────────────────────────────────────────────

def load_samples(jsonl_path, audio_dir):
    samples = []
    n_missing = 0
    for line in open(jsonl_path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        path = os.path.join(audio_dir, f"{r['vid']}.wav")
        if not (os.path.exists(path) and os.path.getsize(path) > 0):
            n_missing += 1
            continue
        samples.append({
            "qid": r["qid"], "query": r["query"], "vid": r["vid"],
            "duration": r.get("duration"), "path": path,
            "windows": r["relevant_windows"],
        })
    return samples, n_missing


def build_prompt(query, think):
    if think:
        return query + FORMAT_INSTRUCTION
    return (
        "[Task: Audio Moment Retrieval]\n"
        f"{query}\n"
        "Output the time span in <answer>start to end</answer> in seconds."
    )


def compute_sliding_metrics(results):
    """results: per-query, each with 'iou' = oracle best-match over segment preds."""
    ious = [r["iou"] for r in results]
    n = len(ious)
    m = {"mIoU_oracle": float(np.mean(ious)) if n else 0.0, "n": n}
    for t in [0.3, 0.5, 0.7]:
        m[f"R@{t}_oracle"] = float(np.mean([i >= t for i in ious])) if n else 0.0
    for level, fn in [("single", lambda r: r["n_windows"] == 1),
                      ("multi",  lambda r: r["n_windows"] >= 2)]:
        sub = [r["iou"] for r in results if fn(r)]
        if sub:
            m[f"mIoU_oracle_{level}"] = float(np.mean(sub))
            m[f"n_{level}"] = len(sub)
            for t in [0.3, 0.5, 0.7]:
                m[f"R@{t}_oracle_{level}"] = float(np.mean([i >= t for i in sub]))
    m.update(recall_precision(results))
    return m


def print_sliding_metrics(m):
    print(f"\n{'='*60}")
    print(f"CASTELLA sliding-window (oracle best-segment)  n={m['n']}")
    print(f"{'='*60}")
    print(f"  mIoU_oracle : {m['mIoU_oracle']:.4f}")
    for t in [0.3, 0.5, 0.7]:
        print(f"  R@{t}_oracle : {m[f'R@{t}_oracle']:.4f}")
    print()
    for level in ["single", "multi"]:
        if f"mIoU_oracle_{level}" in m:
            print(f"  [{level:6s} n={m[f'n_{level}']:4d}] mIoU={m[f'mIoU_oracle_{level}']:.4f}  "
                  f"R@0.3={m[f'R@0.3_oracle_{level}']:.4f}  "
                  f"R@0.5={m[f'R@0.5_oracle_{level}']:.4f}  "
                  f"R@0.7={m[f'R@0.7_oracle_{level}']:.4f}")
    print()
    print_recall(m)
    print(f"{'='*60}\n")


def run_sliding(args):
    """Slide a seg_len-second window over each audio; run the model per segment
    (each segment is within the model's trained output range), offset predictions
    to global time, and score each query by oracle best-match over its segments."""
    from models.model import load_model

    samples, n_missing = load_samples(args.jsonl, args.audio_dir)
    print(f"Loaded {len(samples)} queries (skipped {n_missing} w/o audio)")
    if args.limit:
        samples = samples[:args.limit]
    shard = samples[args.shard::args.num_shards]
    print(f"[shard {args.shard}/{args.num_shards}] {len(shard)} queries, seg_len={args.seg_len}s, bs={args.batch_size}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {"model_path": args.model_path, "lora": not args.no_lora,
              "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
              "freeze_audio_tower": True, "freeze_projector": False, "ckpt": args.ckpt}
    print(f"Loading model: base={args.model_path}\n               ckpt={args.ckpt}")
    model, processor = load_model(config)
    model = model.to(device).eval()

    # Build flat list of (query_idx, seg_start_sec, seg_wav) work items.
    seg_samples = SAMPLE_RATE * args.seg_len
    work = []   # (qi, seg_start_sec, chunks, prompt)
    per_query = {}  # qi -> sample
    for qi, s in enumerate(shard):
        try:
            wav = load_audio(s["path"])
        except Exception:
            continue
        per_query[qi] = s
        n_seg = max(1, (len(wav) + seg_samples - 1) // seg_samples)
        prompt = build_prompt(s["query"], args.think)
        for k in range(n_seg):
            seg = wav[k * seg_samples : (k + 1) * seg_samples]
            if len(seg) < SAMPLE_RATE:
                continue
            work.append((qi, k * args.seg_len, chunk_audio(seg), prompt))

    print(f"[shard {args.shard}] {len(work)} segment-inferences over {len(per_query)} queries")
    preds_by_q = {qi: [] for qi in per_query}

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    n_batches = (len(work) + args.batch_size - 1) // args.batch_size
    for bi in tqdm(range(n_batches), desc=f"slide{args.shard}"):
        batch = work[bi * args.batch_size : (bi + 1) * args.batch_size]
        batch_chunks = [w[2] for w in batch]
        batch_prompts = [w[3] for w in batch]
        try:
            inputs = prepare_batch_inputs(processor, batch_chunks, batch_prompts, device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                    input_features=inputs["input_features"],
                    feature_attention_mask=inputs["feature_attention_mask"],
                    n_chunks=inputs["n_chunks"], **gen_kwargs)
            input_len = inputs["input_ids"].shape[1]
            outs = processor.tokenizer.batch_decode(gen[:, input_len:], skip_special_tokens=True)
            for (qi, seg_start, _, _), out in zip(batch, outs):
                pred = parse_answer(out)
                if pred:
                    preds_by_q[qi].append({"seg_start": seg_start,
                                           "pred": [pred[0] + seg_start, pred[1] + seg_start],
                                           "raw": out})
        except torch.cuda.OutOfMemoryError:
            print(f"[shard {args.shard}] OOM at batch {bi}, skipping")
            torch.cuda.empty_cache()

    results = []
    for qi, s in per_query.items():
        seg_preds = preds_by_q[qi]
        best, best_pred = 0.0, None
        for sp in seg_preds:
            v = best_iou(tuple(sp["pred"]), s["windows"])
            if v > best:
                best, best_pred = v, sp["pred"]
        results.append({"qid": s["qid"], "query": s["query"], "vid": s["vid"],
                        "windows": s["windows"], "n_windows": len(s["windows"]),
                        "seg_preds": [sp["pred"] for sp in seg_preds],
                        "best_pred": best_pred, "iou": best})

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out = {"results": results, "mode": "sliding",
           "config": {"ckpt": args.ckpt, "model_path": args.model_path,
                      "seg_len": args.seg_len, "shard": args.shard,
                      "num_shards": args.num_shards, "think": args.think}}
    if args.num_shards == 1:
        out["metrics"] = compute_sliding_metrics(results)
        print_sliding_metrics(out["metrics"])
    with open(args.output, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved → {args.output}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_merge(args):
    inputs = []
    for pat in args.merge_inputs:
        inputs.extend(sorted(glob.glob(pat)))
    print(f"Merging {len(inputs)} shard files: {inputs}")
    results = []
    sliding = False
    for f in inputs:
        d = json.load(open(f))
        sliding = sliding or d.get("mode") == "sliding"
        results.extend(d["results"])
    if sliding:
        metrics = compute_sliding_metrics(results)
        print_sliding_metrics(metrics)
    else:
        metrics = compute_metrics(results)
        print_metrics(metrics)
    os.makedirs(os.path.dirname(os.path.abspath(args.merge_output)), exist_ok=True)
    with open(args.merge_output, "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"Saved → {args.merge_output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",           default=None)
    parser.add_argument("--model_path",     default=MODEL_PATH)
    parser.add_argument("--jsonl",          default=DEFAULT_JSONL)
    parser.add_argument("--audio_dir",      default=DEFAULT_AUDIO)
    parser.add_argument("--output",         default=None)
    parser.add_argument("--shard",          type=int, default=0)
    parser.add_argument("--num_shards",     type=int, default=1)
    parser.add_argument("--batch_size",     type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--think",          action="store_true")
    parser.add_argument("--no_lora",        action="store_true")
    parser.add_argument("--limit",          type=int, default=0, help="smoke test: only first N samples")
    parser.add_argument("--sliding",        action="store_true",
                        help="slide seg_len-second windows over audio, offset preds, oracle best-segment scoring")
    parser.add_argument("--seg_len",        type=int, default=60)
    # merge mode
    parser.add_argument("--merge",          action="store_true")
    parser.add_argument("--merge_inputs",   nargs="+", default=[])
    parser.add_argument("--merge_output",   default=None)
    args = parser.parse_args()

    if args.merge:
        run_merge(args)
        return

    if args.sliding:
        assert args.output, "--output required"
        run_sliding(args)
        return

    assert args.output, "--output required for eval mode"
    from models.model import load_model

    samples, n_missing = load_samples(args.jsonl, args.audio_dir)
    print(f"Loaded {len(samples)} queries (skipped {n_missing} w/o audio)")
    if args.limit:
        samples = samples[:args.limit]
    shard = samples[args.shard::args.num_shards]
    print(f"[shard {args.shard}/{args.num_shards}] {len(shard)} queries, bs={args.batch_size}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "model_path": args.model_path,
        "lora": not args.no_lora, "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.1,
        "freeze_audio_tower": True, "freeze_projector": False,
        "ckpt": args.ckpt,
    }
    print(f"Loading model: base={args.model_path}\n               ckpt={args.ckpt}")
    model, processor = load_model(config)
    model = model.to(device).eval()

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
    results = []
    n_batches = (len(shard) + args.batch_size - 1) // args.batch_size

    for bi in tqdm(range(n_batches), desc=f"shard{args.shard}"):
        batch = shard[bi * args.batch_size : (bi + 1) * args.batch_size]
        batch_chunks, batch_prompts, batch_meta = [], [], []
        for s in batch:
            try:
                wav = load_audio(s["path"])
            except Exception:
                continue
            batch_chunks.append(chunk_audio(wav))
            batch_prompts.append(build_prompt(s["query"], args.think))
            batch_meta.append(s)
        if not batch_chunks:
            continue
        try:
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
            input_len = inputs["input_ids"].shape[1]
            output_texts = processor.tokenizer.batch_decode(
                generated_ids[:, input_len:], skip_special_tokens=True
            )
            for s, out in zip(batch_meta, output_texts):
                pred = parse_answer(out)
                results.append({
                    "qid":        s["qid"],
                    "query":      s["query"],
                    "vid":        s["vid"],
                    "windows":    s["windows"],
                    "n_windows":  len(s["windows"]),
                    "pred":       list(pred) if pred else None,
                    "raw_output": out,
                    "iou":        best_iou(pred, s["windows"]),
                })
        except torch.cuda.OutOfMemoryError:
            print(f"[shard {args.shard}] OOM at batch {bi}, skipping")
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out = {"results": results,
           "config": {"ckpt": args.ckpt, "model_path": args.model_path,
                      "shard": args.shard, "num_shards": args.num_shards,
                      "think": args.think}}
    if args.num_shards == 1:
        out["metrics"] = compute_metrics(results)
        print_metrics(out["metrics"])
    with open(args.output, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
