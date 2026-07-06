"""Organize eval_results into model → dataset → metrics.json hierarchy."""

import json
import os
import re
from pathlib import Path

BASE = Path("/home/irteam/Qwen2Audio-GRPO/eval_results")
OUT = BASE / "organized"


# ─── CM-Test helpers ──────────────────────────────────────────────────────────

def _safe_float(s):
    return float(s.rstrip("."))


def parse_answer_segment(text):
    """Extract [start, end] from model output text."""
    if not isinstance(text, str):
        return None
    m = re.search(r"<answer>\s*([\d.]+\.?)\s*(?:to|-)\s*([\d.]+\.?)", text)
    if m:
        try:
            return [_safe_float(m.group(1)), _safe_float(m.group(2))]
        except ValueError:
            pass
    m = re.search(r"([\d.]+\.?)\s*(?:to|-)\s*([\d.]+\.?)\s*second", text, re.IGNORECASE)
    if m:
        try:
            return [_safe_float(m.group(1)), _safe_float(m.group(2))]
        except ValueError:
            pass
    m = re.search(r"'start_time':\s*'?([\d.]+)'?.*?'end_time':\s*'?([\d.]+)'?", text)
    if m:
        try:
            return [_safe_float(m.group(1)), _safe_float(m.group(2))]
        except ValueError:
            pass
    return None


def parse_gt_segment(text):
    """Extract [start, end] from GT annotation text."""
    if not isinstance(text, str):
        return None
    m = re.search(r"<answer>\s*([\d.]+\.?)\s*(?:to|-)\s*([\d.]+\.?)", text)
    if m:
        try:
            return [_safe_float(m.group(1)), _safe_float(m.group(2))]
        except ValueError:
            pass
    m = re.search(r"([\d.]+\.?)\s*(?:to|-)\s*([\d.]+\.?)", text)
    if m:
        try:
            return [_safe_float(m.group(1)), _safe_float(m.group(2))]
        except ValueError:
            pass
    return None


def iou(a, b):
    inter_start = max(a[0], b[0])
    inter_end = min(a[1], b[1])
    inter = max(0.0, inter_end - inter_start)
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def compute_cm_metrics_from_batched(json_path):
    """Compute R1@0.3/0.5/0.7 and mIoU from raw batched eval output."""
    with open(json_path) as f:
        batches = json.load(f)

    ious = []
    num_no_pred = 0

    for batch in batches:
        gts = batch.get("ground_truth", [])
        preds = batch.get("text", [])
        for gt_raw, pred_raw in zip(gts, preds):
            # GT may be a list of strings
            if isinstance(gt_raw, list):
                gt_raw = gt_raw[0] if gt_raw else ""
            if isinstance(pred_raw, list):
                pred_raw = pred_raw[0] if pred_raw else ""

            gt_seg = parse_gt_segment(gt_raw)
            pred_seg = parse_answer_segment(pred_raw)

            if pred_seg is None:
                num_no_pred += 1
                ious.append(0.0)
            elif gt_seg is None:
                ious.append(0.0)
            else:
                ious.append(iou(pred_seg, gt_seg))

    n = len(ious)
    if n == 0:
        return None

    return {
        "num_samples": n,
        "num_with_pred": n - num_no_pred,
        "num_no_pred": num_no_pred,
        "R1@0.3": round(sum(1 for v in ious if v >= 0.3) / n * 100, 2),
        "R1@0.5": round(sum(1 for v in ious if v >= 0.5) / n * 100, 2),
        "R1@0.7": round(sum(1 for v in ious if v >= 0.7) / n * 100, 2),
        "mIoU": round(sum(ious) / n * 100, 2),
    }


def get_cm_metrics(model_dir: Path):
    """Get CM-test metrics for a model directory."""
    # Prefer pre-computed eval_results.json
    er = model_dir / "eval_results.json"
    if er.exists():
        with open(er) as f:
            d = json.load(f)
        return d.get("metrics", d)

    # Find most recent timestamp subdir with eval_test_epoch_best.json
    ts_dirs = sorted([p for p in model_dir.iterdir() if p.is_dir()])
    for ts in reversed(ts_dirs):
        ep = ts / "eval_test_epoch_best.json"
        if ep.exists():
            return compute_cm_metrics_from_batched(ep)
    return None


# ─── MMAU helpers ─────────────────────────────────────────────────────────────

def extract_option(text):
    if not text or not isinstance(text, str):
        return None
    m = re.search(r"<answer>\s*\(([ABCD])\)", text)
    if m:
        return m.group(1)
    m = re.search(r"\(([ABCD])\)", text)
    if m:
        return m.group(1)
    return None


def get_mmau_subcategory_acc(subcat_dir: Path):
    """Get accuracy for one MMAU subcategory dir (sound/music/speech)."""
    ts_dirs = sorted([p for p in subcat_dir.iterdir() if p.is_dir()])
    if not ts_dirs:
        return None

    ts = ts_dirs[-1]  # most recent

    # Try extracted answers (most accurate)
    for fname in ["extracted_answers_v3.json", "extracted_answers_v2.json", "extracted_answers.json"]:
        fp = ts / fname
        if not fp.exists():
            continue
        with open(fp) as f:
            d = json.load(f)
        if not isinstance(d, list) or not d:
            continue
        key = "correct_v3" if "correct_v3" in d[0] else ("correct_v2" if "correct_v2" in d[0] else "correct")
        correct = sum(1 for x in d if x.get(key, False))
        return correct / len(d) * 100

    # Fall back to raw batched output
    ep = ts / "eval_test_epoch_best.json"
    if ep.exists():
        with open(ep) as f:
            batches = json.load(f)
        if not isinstance(batches, list):
            return None
        correct = total = 0
        for batch in batches:
            for gt, pred in zip(batch.get("ground_truth", []), batch.get("text", [])):
                total += 1
                if isinstance(pred, list):
                    pred = pred[0] if pred else ""
                if extract_option(gt) == extract_option(pred) and extract_option(gt):
                    correct += 1
        return correct / total * 100 if total else None

    return None


def get_mmau_metrics(mmau_dir: Path):
    """Get MMAU metrics (sound, music, speech, average) for a model."""
    results = {}
    for sub in ["sound", "music", "speech"]:
        sub_dir = mmau_dir / sub
        if not sub_dir.exists():
            continue
        acc = get_mmau_subcategory_acc(sub_dir)
        if acc is not None:
            results[sub] = round(acc, 2)

    if not results:
        return None

    avg = sum(results.values()) / len(results)
    return {**results, "average": round(avg, 2)}


# ─── Model mapping ────────────────────────────────────────────────────────────

# Maps clean model name → {dataset: source_dir_path}
MODEL_MAP = {
    "base": {
        "mmau": BASE / "mmau_base",
    },
    "grpo_5k": {
        "mmau": BASE / "mmau_grpo5k",
        "cm_test": BASE / "cm_test" / "grpo_5k_full",
    },
    "grpo_15k": {
        "cm_test": BASE / "cm_test" / "grpo_15k_full",
    },
    "sft_cot_5k": {
        "cm_test": BASE / "cm_test" / "sft_cot_5k",
    },
    "sft_ans_5k": {
        "cm_test": BASE / "cm_test" / "sft_ans_5k",
    },
    "sft_cot_15k": {
        "cm_test": BASE / "cm_test" / "sft_cot_15k",
    },
    "sft_cot_15k_500tok": {
        "cm_test": BASE / "cm_test" / "sft_cot_15k_500tok",
    },
    "sft_cot_100k": {
        "cm_test": BASE / "cm_test" / "sft_cot_100k",
    },
    "sft_cot_100k_500tok": {
        "cm_test": BASE / "cm_test" / "sft_cot_100k_500tok",
    },
    "sft_cot_100k_compact": {
        "cm_test": BASE / "cm_test" / "sft_cot_100k_compact",
    },
    "sft_cot_100k_compact_500tok": {
        "cm_test": BASE / "cm_test" / "sft_cot_100k_compact_500tok",
    },
    "sft_cot_100k_compact_lr1e5": {
        "cm_test": BASE / "cm_test" / "sft_cot_100k_compact_lr1e5",
    },
    "grpo_timeline_57k": {
        "cm_test": BASE / "cm_test" / "grpo_timeline_57k",
    },
    "sft_42k": {
        "mmau": BASE / "mmau_sft42k",
    },
    "sft_57k": {
        "mmau": BASE / "mmau_sft57k",
    },
    "grpo_42k": {
        "mmau": BASE / "mmau_grpo42k",
    },
}


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    summary = {}

    for model_name, datasets in MODEL_MAP.items():
        model_out = OUT / model_name
        summary[model_name] = {}

        for dataset, src_dir in datasets.items():
            if not src_dir.exists():
                print(f"  [SKIP] {model_name}/{dataset}: {src_dir} not found")
                continue

            dst = model_out / dataset
            dst.mkdir(parents=True, exist_ok=True)

            metrics = None
            if dataset == "cm_test":
                metrics = get_cm_metrics(src_dir)
            elif dataset == "mmau":
                metrics = get_mmau_metrics(src_dir)

            if metrics is None:
                print(f"  [FAIL] {model_name}/{dataset}: could not extract metrics")
                continue

            metrics_path = dst / "metrics.json"
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

            summary[model_name][dataset] = metrics
            print(f"  [OK]   {model_name}/{dataset}: {metrics}")

    # Write summary
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote {OUT / 'summary.json'}")
    print_table(summary)


def print_table(summary):
    print("\n" + "=" * 80)
    print("CM-TEST (R1@0.3 / R1@0.5 / mIoU)")
    print("=" * 80)
    for model, datasets in sorted(summary.items()):
        m = datasets.get("cm_test")
        if m:
            print(f"  {model:<35} R1@0.3={m.get('R1@0.3','?'):>6}  R1@0.5={m.get('R1@0.5','?'):>6}  mIoU={m.get('mIoU','?'):>6}")

    print("\n" + "=" * 80)
    print("MMAU (Sound / Average)")
    print("=" * 80)
    for model, datasets in sorted(summary.items()):
        m = datasets.get("mmau")
        if m:
            print(f"  {model:<35} Sound={m.get('sound','?'):>5}  Avg={m.get('average','?'):>5}")


if __name__ == "__main__":
    main()
