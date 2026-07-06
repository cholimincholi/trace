"""
Post-process runner eval output → compute per-sample IoU.

Usage:
    python compute_iou_from_results.py \
        --input eval_results/amr_train30k/hard_think_1ep/eval_test_epoch_best.json \
        --ann _DATASETS/AudioCapsConcat_v3/sft_hard_amr_30k.json \
        --output eval_results/amr_train30k/hard_think_1ep/with_iou.json
"""
import argparse, json, re
import numpy as np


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
    return None


def iou(pred, gt):
    ps, pe = pred
    gs, ge = gt
    inter = max(0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="eval_test_epoch_best.json from runner")
    parser.add_argument("--ann",    required=True, help="original annotation JSON (for difficulty labels)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.input) as f:
        raw = json.load(f)

    with open(args.ann) as f:
        ann_data = json.load(f)
    ann_list = ann_data["annotation"] if "annotation" in ann_data else ann_data
    id2meta = {a["recipe_id"]: a for a in ann_list}
    path2meta = {a["path"]: a for a in ann_list}

    results = []
    for batch in raw:
        ids    = batch["id"]           if isinstance(batch["id"], list)           else [batch["id"]]
        gts    = batch["ground_truth"] if isinstance(batch["ground_truth"], list) else [batch["ground_truth"]]
        texts  = batch["text"]         if isinstance(batch["text"], list)         else [batch["text"]]

        for rid, gt_text, gen_text in zip(ids, gts, texts):
            gt   = parse_answer(gt_text)
            pred = parse_answer(gen_text)
            score = iou(pred, gt) if (pred and gt) else 0.0
            meta = id2meta.get(rid) or path2meta.get(rid, {})
            results.append({
                "recipe_id":  rid,
                "gt":         list(gt) if gt else None,
                "pred":       list(pred) if pred else None,
                "raw_output": gen_text,
                "iou":        score,
                "difficulty": meta.get("difficulty", {}),
            })

    ious = [r["iou"] for r in results]
    metrics = {"mIoU": float(np.mean(ious)), "n": len(ious)}
    for t in [0.3, 0.5, 0.7]:
        metrics[f"R@{t}"] = float(np.mean([i >= t for i in ious]))
    for lvl in ["easy", "medium", "hard"]:
        sub = [r["iou"] for r in results if r.get("difficulty", {}).get("level") == lvl]
        if sub:
            metrics[f"mIoU_{lvl}"] = float(np.mean(sub))
            for t in [0.3, 0.5, 0.7]:
                metrics[f"R@{t}_{lvl}"] = float(np.mean([i >= t for i in sub]))

    print(f"n={metrics['n']}  mIoU={metrics['mIoU']:.4f}")
    for lvl in ["easy", "medium", "hard"]:
        if f"mIoU_{lvl}" in metrics:
            print(f"  {lvl:6s}  mIoU={metrics[f'mIoU_{lvl}']:.4f}")

    import os; os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
