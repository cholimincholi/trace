#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen2-Audio GRPO Audio Moment Retrieval → TVG eval pipeline

GRPO model outputs use <think>...</think><answer>X.X to Y.Y</answer> format.

Usage:
    python convert_and_eval_grpo.py \
        --pred /path/to/eval_test_epoch_best.json \
        --gt   /path/to/unav100-subset_reformatted.json \
        --output-dir /path/to/output
"""

import json
import re
import argparse
from pathlib import Path


# ============================================================
# Timestamp Parsing Utilities (GRPO-specific)
# ============================================================

def parse_grpo_pred(text):
    """Parse GRPO model output: <answer>X.X to Y.Y</answer>

    Returns: (list_of_segments, status)
    """
    if not text or not text.strip():
        return [], "EMPTY"

    # Try <answer> tags first
    answer_matches = re.findall(r'<answer>(.*?)</answer>', text, re.DOTALL)
    search_text = answer_matches[-1].strip() if answer_matches else text.strip()

    # Parse "X.X to Y.Y" or "X.X - Y.Y" patterns
    matches = re.findall(r'(\d+\.?\d*)\s*(?:to|and|-|–)\s*(\d+\.?\d*)', search_text, re.IGNORECASE)
    if matches:
        segments = []
        for start_str, end_str in matches:
            s, e = float(start_str), float(end_str)
            if s > e:
                s, e = e, s
            segments.append([s, e])
        return segments, "OK"

    # Fallback: angle brackets <start> <end>
    bracket_matches = re.findall(r'<(\d+\.?\d*)>\s*<(\d+\.?\d*)>', text)
    if bracket_matches:
        segments = []
        for start_str, end_str in bracket_matches:
            s, e = float(start_str), float(end_str)
            if s > e:
                s, e = e, s
            segments.append([s, e])
        return segments, "OK"

    return [], "PARSE_FAIL"


def extract_all_timestamps(text):
    """Extract all timestamp segments from GT text."""
    if not text:
        return []

    text = re.sub(r'</?s>|<unk>', '', text).strip()
    if not text:
        return []

    # Pattern 1: angle brackets <start> <end>
    bracket_pattern = r'<(\d+\.?\d*)>\s*<(\d+\.?\d*)>'
    bracket_matches = re.findall(bracket_pattern, text)
    if bracket_matches:
        timestamps = []
        for start_str, end_str in bracket_matches:
            s, e = float(start_str), float(end_str)
            if s > e:
                s, e = e, s
            timestamps.append([s, e])
        return timestamps

    # Pattern 2: dash or "to" format
    pattern = r'(\d+\.?\d*)\s*(?:-|to)\s*(\d+\.?\d*)\s*(?:seconds?)?'
    matches = re.findall(pattern, text)

    timestamps = []
    for start_str, end_str in matches:
        s, e = float(start_str), float(end_str)
        if s > e:
            s, e = e, s
        timestamps.append([s, e])

    return timestamps


# ============================================================
# Step 1: Convert eval predictions → fmt format
# ============================================================

def convert_eval_to_fmt(eval_path):
    with open(eval_path) as f:
        batches = json.load(f)

    fmt = {}
    stats = {"OK": 0, "EMPTY": 0, "PARSE_FAIL": 0}

    global_idx = 0
    for batch in batches:
        ids = batch["id"]
        gts = batch["ground_truth"]
        preds = batch["text"]

        for i in range(len(ids)):
            file_path = ids[i]
            pred_segments, status = parse_grpo_pred(preds[i])

            stats[status] += 1
            vid = Path(file_path).stem

            # Clean raw pred for display
            raw = preds[i].strip()[:200]

            fmt[str(global_idx)] = {
                "timestamp": pred_segments,
                "vid": vid,
                "raw_pred": raw,
                "status": status,
            }
            global_idx += 1

    print(f"[Step 1] Converted {global_idx} predictions")
    print(f"  OK: {stats['OK']}, EMPTY: {stats['EMPTY']}, PARSE_FAIL: {stats['PARSE_FAIL']}")
    print(f"  Success rate: {stats['OK']/max(global_idx,1)*100:.1f}%")

    return fmt


# ============================================================
# Step 2: Build GT annotations
# ============================================================

def build_gt_from_eval(eval_path):
    """Build GT from the eval output file (ground_truth field)."""
    with open(eval_path) as f:
        batches = json.load(f)

    annotations = []
    global_idx = 0
    fail_count = 0

    for batch in batches:
        ids = batch["id"]
        gts = batch["ground_truth"]

        for i in range(len(ids)):
            vid = Path(ids[i]).stem
            segments = extract_all_timestamps(gts[i])

            if not segments:
                fail_count += 1
                segments = [[0, 60]]

            annotations.append({
                "id": global_idx,
                "image_id": vid,
                "caption": gts[i],
                "segments": segments,
                "timestamp": segments[0],
            })
            global_idx += 1

    print(f"[Step 2a] Built GT from eval file: {global_idx} samples ({fail_count} parse failures)")

    multi = sum(1 for a in annotations if len(a["segments"]) > 1)
    if multi > 0:
        print(f"  Multi-segment GT: {multi}/{global_idx} ({multi/global_idx*100:.1f}%)")

    return {"annotations": annotations}


def build_gt_from_reformatted(gt_path):
    """Build GT from reformatted annotation file."""
    with open(gt_path) as f:
        data = json.load(f)

    annotations_list = data["annotation"] if isinstance(data, dict) and "annotation" in data else data

    annotations = []
    fail_count = 0

    for ann in annotations_list:
        if "qid" in ann:
            qid = int(ann["qid"])
        elif "recipe_id" in ann:
            num_match = re.search(r'(\d+)', ann["recipe_id"])
            qid = int(num_match.group(1)) if num_match else len(annotations)
        else:
            qid = len(annotations)

        text = ann["text"]
        caption_query = ann["Q"]
        path = ann["path"]
        duration = ann.get("duration", ann.get("total_duration", 60))

        segments = extract_all_timestamps(text)
        if not segments:
            fail_count += 1
            segments = [[0, duration]]

        cap_match = re.search(r'"([^"]+)"', caption_query)
        if not cap_match:
            cap_match = re.search(r"'([^']+)'", caption_query)
        caption = cap_match.group(1) if cap_match else caption_query

        vid = Path(path).stem

        annotations.append({
            "id": qid,
            "image_id": vid,
            "caption": caption,
            "segments": segments,
            "timestamp": segments[0],
            "duration": duration,
        })

    print(f"[Step 2b] Built GT from reformatted file: {len(annotations)} samples ({fail_count} parse failures)")

    multi = sum(1 for a in annotations if len(a["segments"]) > 1)
    if multi > 0:
        print(f"  Multi-segment GT: {multi}/{len(annotations)} ({multi/len(annotations)*100:.1f}%)")

    return {"annotations": annotations}


# ============================================================
# Step 3: Evaluate
# ============================================================

def compute_iou(A, B):
    if not A or not B:
        return 0.0
    intersection = max(0, min(A[1], B[1]) - max(A[0], B[0]))
    union = max(A[1], B[1]) - min(A[0], B[0])
    return intersection / union if union > 0 else 0.0


def compute_max_iou(pred_seg, gt_segments):
    if not pred_seg or not gt_segments:
        return 0.0
    return max(compute_iou(pred_seg, gt_seg) for gt_seg in gt_segments)


def evaluate(fmt_preds, gt_coco):
    gt_lookup = {str(a["id"]): a for a in gt_coco["annotations"]}

    all_ious = []
    per_sample = []

    for qid_str, gt_ann in gt_lookup.items():
        gt_segments = gt_ann.get("segments", [gt_ann["timestamp"]])
        pred_entry = fmt_preds.get(qid_str)

        if pred_entry is None or not pred_entry.get("timestamp"):
            iou_score = 0.0
            pred_ts = []
        else:
            pred_ts = pred_entry["timestamp"][0]
            iou_score = compute_max_iou(pred_ts, gt_segments)

        all_ious.append(iou_score)
        per_sample.append({
            "qid": qid_str,
            "gt_segments": gt_segments,
            "pred": pred_ts,
            "iou": round(iou_score, 4),
            "num_gt_segments": len(gt_segments),
            "status": pred_entry.get("status", "MISSING") if pred_entry else "MISSING",
            "caption": gt_ann.get("caption", ""),
        })

    num = len(all_ious)
    thresholds = [0.3, 0.5, 0.7]
    recalls = {}
    for t in thresholds:
        recalls[f"R1@{t}"] = round(sum(1 for x in all_ious if x >= t) * 100 / max(num, 1), 2)

    metrics = {
        "num_samples": num,
        "num_with_pred": sum(1 for s in per_sample if s["status"] == "OK"),
        "num_no_pred": sum(1 for s in per_sample if s["status"] != "OK"),
        **recalls,
        "mIoU": round(sum(all_ious) * 100 / max(num, 1), 2),
    }

    return metrics, per_sample


def print_metrics(metrics, title=""):
    print(f"\n{'='*60}")
    if title:
        print(f"  {title}")
        print(f"{'='*60}")
    print(f"  Samples: {metrics['num_samples']} (pred OK: {metrics['num_with_pred']}, no pred: {metrics['num_no_pred']})")
    print(f"  R1@0.3: {metrics['R1@0.3']:.2f}%")
    print(f"  R1@0.5: {metrics['R1@0.5']:.2f}%")
    print(f"  R1@0.7: {metrics['R1@0.7']:.2f}%")
    print(f"  mIoU:   {metrics['mIoU']:.2f}%")
    print(f"{'='*60}\n")


def analyze_per_sample(per_sample, top_k=10):
    sorted_by_iou = sorted(per_sample, key=lambda x: x["iou"], reverse=True)

    def fmt_gt(s):
        if s["num_gt_segments"] == 1:
            return str(s["gt_segments"][0])
        return f"{s['gt_segments']} ({s['num_gt_segments']}segs)"

    print(f"\n--- Top {top_k} best predictions ---")
    for s in sorted_by_iou[:top_k]:
        print(f"  IoU={s['iou']:.3f} | GT={fmt_gt(s)} | Pred={s['pred']} | {s['caption'][:50]}")

    print(f"\n--- Bottom {top_k} worst predictions (with pred) ---")
    with_pred = [s for s in sorted_by_iou if s["status"] == "OK"]
    for s in list(reversed(with_pred))[:top_k]:
        print(f"  IoU={s['iou']:.3f} | GT={fmt_gt(s)} | Pred={s['pred']} | {s['caption'][:50]}")

    statuses = {}
    for s in per_sample:
        st = s["status"]
        statuses[st] = statuses.get(st, 0) + 1
    print(f"\n--- Status breakdown ---")
    for st, cnt in sorted(statuses.items(), key=lambda x: -x[1]):
        print(f"  {st}: {cnt} ({cnt/len(per_sample)*100:.1f}%)")

    seg_counts = {}
    for s in per_sample:
        n = s["num_gt_segments"]
        seg_counts[n] = seg_counts.get(n, 0) + 1
    if any(k > 1 for k in seg_counts):
        print(f"\n--- GT segment count distribution ---")
        for n, cnt in sorted(seg_counts.items()):
            label = f"{n} segment{'s' if n > 1 else ' '}"
            print(f"  {label}: {cnt} ({cnt/len(per_sample)*100:.1f}%)")

        print(f"\n--- mIoU by GT segment count ---")
        for n in sorted(seg_counts.keys()):
            samples = [s for s in per_sample if s["num_gt_segments"] == n]
            ious = [s["iou"] for s in samples]
            avg = sum(ious) / len(ious) if ious else 0
            r3 = sum(1 for x in ious if x >= 0.3) * 100 / len(ious) if ious else 0
            r5 = sum(1 for x in ious if x >= 0.5) * 100 / len(ious) if ious else 0
            print(f"  {n} seg: mIoU={avg*100:.2f}% R1@0.3={r3:.1f}% R1@0.5={r5:.1f}% (n={len(ious)})")

    ious = [s["iou"] for s in per_sample]
    bins = [(0, 0.001), (0.001, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0), (1.0, 1.001)]
    print(f"\n--- IoU distribution ---")
    for lo, hi in bins:
        cnt = sum(1 for x in ious if lo <= x < hi)
        label = f"[{lo:.1f}, {hi:.1f})" if hi <= 1.0 else "  1.0"
        bar = "#" * cnt
        print(f"  {label}: {cnt:3d} ({cnt/len(ious)*100:5.1f}%) {bar}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Qwen2-Audio GRPO AMR -> TVG Eval Pipeline")
    parser.add_argument("--pred", type=str, required=True,
                        help="GRPO inference output (batched JSON)")
    parser.add_argument("--gt", type=str, default=None,
                        help="Reformatted GT file. If not provided, GT is extracted from --pred file.")
    parser.add_argument("--output-dir", type=str, default="./grpo_eval_output",
                        help="Output directory")
    parser.add_argument("--no-analyze", action="store_true",
                        help="Skip detailed analysis")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Convert predictions
    fmt_preds = convert_eval_to_fmt(args.pred)

    # Step 2: Build GT
    eval_gt = build_gt_from_eval(args.pred)

    ext_gt = None
    if args.gt:
        ext_gt = build_gt_from_reformatted(args.gt)

    # Step 3: Evaluate
    metrics, per_sample = evaluate(fmt_preds, eval_gt)
    print_metrics(metrics, title=f"GRPO Results (GT from eval file, {metrics['num_samples']} samples)")

    # Save only final results
    results = {"metrics": metrics, "per_sample": per_sample}
    with open(output_dir / "eval_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {output_dir / 'eval_results.json'}")

    if ext_gt:
        ext_metrics, ext_per_sample = evaluate(fmt_preds, ext_gt)
        print_metrics(ext_metrics, title=f"GRPO Results (GT from reformatted file, {ext_metrics['num_samples']} samples)")

    if not args.no_analyze:
        analyze_per_sample(per_sample)


if __name__ == "__main__":
    main()
