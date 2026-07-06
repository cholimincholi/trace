"""
Evaluate timeline accuracy of <think> segments via Hungarian matching.

Usage:
    python eval_timeline.py \
        --pred eval_results/timeline/sft_5k/eval_test_epoch_best.json \
        --gt _DATASETS/AudioCapsConcat_Test/cot_sft_grounding_0k.json \
        --output eval_results/timeline/sft_5k/timeline_results.json
"""

import argparse
import json
import re
import numpy as np
from scipy.optimize import linear_sum_assignment


def parse_think_segments(text):
    """Extract (start, end, caption) tuples from <think> block."""
    think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    if not think_match:
        think_match = re.search(r'<think>(.*)', text, re.DOTALL)
    if not think_match:
        return []

    content = think_match.group(1)
    segments = []
    for m in re.finditer(r'(\d+\.?\d*)\s*to\s*(\d+\.?\d*)\s*:\s*([^;]*?)(?:;|$)', content):
        start, end, caption = float(m.group(1)), float(m.group(2)), m.group(3).strip()
        if end > start:
            segments.append((start, end, caption))
    return segments


def parse_gt_segments(text):
    """Extract (start, end, caption) tuples from GT CoT text."""
    return parse_think_segments(text)


def compute_iou(seg1, seg2):
    """Compute IoU between two (start, end) segments."""
    s1, e1 = seg1
    s2, e2 = seg2
    inter_start = max(s1, s2)
    inter_end = min(e1, e2)
    if inter_end <= inter_start:
        return 0.0
    inter = inter_end - inter_start
    union = (e1 - s1) + (e2 - s2) - inter
    return inter / union if union > 0 else 0.0


def hungarian_match(pred_segs, gt_segs):
    """
    Hungarian matching between pred and GT segments.
    Returns matched pairs with IoU, unmatched pred (hallucination), unmatched GT (missed).
    """
    n_pred = len(pred_segs)
    n_gt = len(gt_segs)

    if n_pred == 0 and n_gt == 0:
        return [], [], []
    if n_pred == 0:
        return [], [], list(range(n_gt))
    if n_gt == 0:
        return [], list(range(n_pred)), []

    # Cost matrix: negative IoU (Hungarian minimizes)
    cost = np.zeros((n_pred, n_gt))
    for i, ps in enumerate(pred_segs):
        for j, gs in enumerate(gt_segs):
            cost[i, j] = -compute_iou(ps[:2], gs[:2])

    row_ind, col_ind = linear_sum_assignment(cost)

    matched = []
    matched_pred = set()
    matched_gt = set()
    for r, c in zip(row_ind, col_ind):
        iou = -cost[r, c]
        matched.append((r, c, iou))
        matched_pred.add(r)
        matched_gt.add(c)

    unmatched_pred = [i for i in range(n_pred) if i not in matched_pred]
    unmatched_gt = [j for j in range(n_gt) if j not in matched_gt]

    return matched, unmatched_pred, unmatched_gt


def evaluate(pred_path, gt_path, output_path=None):
    # Load predictions
    with open(pred_path) as f:
        preds = json.load(f)

    # Load GT
    with open(gt_path) as f:
        gt_data = json.load(f)
    gt_anns = gt_data["annotation"]

    # Build GT map by audio filename
    gt_map = {}
    for ann in gt_anns:
        fname = ann["path"].split("/")[-1]
        gt_map[fname] = ann

    all_ious = []
    all_matched_ious = []
    per_sample = []
    total_pred_segs = 0
    total_gt_segs = 0
    total_matched = 0
    total_halluc = 0
    total_missed = 0

    # Flatten batched predictions: each entry may have lists of ids/texts
    flat_preds = []
    for item in preds:
        ids = item["id"] if isinstance(item["id"], list) else [item["id"]]
        texts = item["text"] if isinstance(item["text"], list) else [item["text"]]
        for audio_id, text in zip(ids, texts):
            flat_preds.append({"id": audio_id, "text": text})

    for item in flat_preds:
        audio_id = item["id"]
        fname = audio_id.split("/")[-1]
        pred_text = item["text"]

        if fname not in gt_map:
            continue

        gt_ann = gt_map[fname]
        gt_text = gt_ann["text"]

        pred_segs = parse_think_segments(pred_text)
        gt_segs = parse_gt_segments(gt_text)

        matched, unmatched_pred, unmatched_gt = hungarian_match(pred_segs, gt_segs)

        total_pred_segs += len(pred_segs)
        total_gt_segs += len(gt_segs)
        total_matched += len(matched)
        total_halluc += len(unmatched_pred)
        total_missed += len(unmatched_gt)

        matched_ious = [iou for _, _, iou in matched]
        # Include missed GT segments as IoU=0
        sample_ious = matched_ious + [0.0] * len(unmatched_gt)
        all_matched_ious.extend(sample_ious)

        # Per-sample mIoU (including missed as 0)
        sample_miou = np.mean(sample_ious) if sample_ious else 0.0
        all_ious.append(sample_miou)

        per_sample.append({
            "audio": fname,
            "n_pred_segs": len(pred_segs),
            "n_gt_segs": len(gt_segs),
            "n_matched": len(matched),
            "n_halluc": len(unmatched_pred),
            "n_missed": len(unmatched_gt),
            "matched_ious": matched_ious,
            "sample_miou": round(sample_miou, 4),
        })

    # Aggregate metrics
    metrics = {
        "num_samples": len(all_ious),
        "segment_mIoU": round(np.mean(all_matched_ious), 4) if all_matched_ious else 0.0,
        "sample_mIoU": round(np.mean(all_ious), 4) if all_ious else 0.0,
        "total_pred_segments": total_pred_segs,
        "total_gt_segments": total_gt_segs,
        "total_matched": total_matched,
        "total_hallucinated": total_halluc,
        "total_missed": total_missed,
        "avg_pred_segs_per_sample": round(total_pred_segs / len(all_ious), 2) if all_ious else 0,
        "avg_gt_segs_per_sample": round(total_gt_segs / len(all_ious), 2) if all_ious else 0,
        "hallucination_rate": round(total_halluc / total_pred_segs, 4) if total_pred_segs > 0 else 0,
        "miss_rate": round(total_missed / total_gt_segs, 4) if total_gt_segs > 0 else 0,
    }

    print("=" * 50)
    print(f"Timeline Evaluation ({metrics['num_samples']} samples)")
    print("=" * 50)
    print(f"  Segment mIoU (matched):  {metrics['segment_mIoU']:.4f}")
    print(f"  Sample mIoU:             {metrics['sample_mIoU']:.4f}")
    print(f"  Pred segments/sample:    {metrics['avg_pred_segs_per_sample']:.1f}")
    print(f"  GT segments/sample:      {metrics['avg_gt_segs_per_sample']:.1f}")
    print(f"  Matched:                 {total_matched}")
    print(f"  Hallucinated (extra):    {total_halluc} ({metrics['hallucination_rate']:.1%})")
    print(f"  Missed:                  {total_missed} ({metrics['miss_rate']:.1%})")
    print("=" * 50)

    if output_path:
        with open(output_path, "w") as f:
            json.dump({"metrics": metrics, "per_sample": per_sample}, f, indent=2)
        print(f"Saved to {output_path}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="Model prediction JSON")
    parser.add_argument("--gt", required=True, help="GT annotation JSON")
    parser.add_argument("--output", default=None, help="Output results JSON")
    args = parser.parse_args()

    evaluate(args.pred, args.gt, args.output)
