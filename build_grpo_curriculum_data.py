"""
Build GRPO curriculum datasets (Stage 1 & 2) via model-guided Gaussian sampling.

Stage 1: 2k medium samples, Gaussian(center=0.35, sigma=0.15) over IoU zone [0.1, 0.6)
Stage 2: Stage 1's 2k + 1k hard samples, Gaussian(center=0.29, sigma=0.15) over same zone

Usage:
    python build_grpo_curriculum_data.py \
        --iou_json eval_results/amr_train30k/hard_think_1ep/with_iou.json \
        --ann _DATASETS/AudioCapsConcat_v3/sft_hard_amr_30k.json \
        --output_dir _DATASETS/grpo_curriculum
"""
import argparse, json, os
import numpy as np


def gaussian_sample(pool, n, center, sigma, seed):
    ious = np.array([r["iou"] for r in pool])
    probs = np.exp(-0.5 * ((ious - center) / sigma) ** 2)
    probs /= probs.sum()
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False, p=probs)
    return [pool[i] for i in sorted(idx)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iou_json",   default="eval_results/amr_train30k/hard_think_1ep/with_iou.json")
    parser.add_argument("--ann",        default="_DATASETS/AudioCapsConcat_v3/sft_hard_amr_30k.json")
    parser.add_argument("--output_dir", default="_DATASETS/grpo_curriculum")
    parser.add_argument("--iou_lo",     type=float, default=0.1)
    parser.add_argument("--iou_hi",     type=float, default=0.6)
    parser.add_argument("--n_medium",   type=int,   default=2000)
    parser.add_argument("--n_hard",     type=int,   default=1000)
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()

    with open(args.iou_json) as f:
        iou_data = json.load(f)
    with open(args.ann) as f:
        ann_data = json.load(f)

    ann_list = ann_data["annotation"]
    path2ann = {a["path"]: a for a in ann_list}

    results = iou_data["results"]
    lo, hi = args.iou_lo, args.iou_hi

    medium_pool = [r for r in results
                   if lo <= r["iou"] < hi
                   and r.get("difficulty", {}).get("level") == "medium"]
    hard_pool   = [r for r in results
                   if lo <= r["iou"] < hi
                   and r.get("difficulty", {}).get("level") == "hard"]

    print(f"Candidate pool  medium={len(medium_pool)}  hard={len(hard_pool)}")

    # Stage 1: 2k medium
    stage1_iou = gaussian_sample(medium_pool, args.n_medium, center=0.35, sigma=0.15, seed=args.seed)
    # Stage 2: Stage1 medium + 1k hard
    hard_sampled = gaussian_sample(hard_pool, args.n_hard, center=0.29, sigma=0.15, seed=args.seed)
    stage2_iou = stage1_iou + hard_sampled

    def to_ann(samples):
        out = []
        for r in samples:
            ann = path2ann.get(r["recipe_id"])
            if ann is None:
                continue
            out.append({**ann, "iou": round(r["iou"], 4)})
        return out

    stage1_ann = to_ann(stage1_iou)
    stage2_ann = to_ann(stage2_iou)

    os.makedirs(args.output_dir, exist_ok=True)

    s1_path = os.path.join(args.output_dir, "grpo_stage1_medium2k.json")
    s2_path = os.path.join(args.output_dir, "grpo_stage2_medhrd3k.json")

    json.dump({"annotation": stage1_ann}, open(s1_path, "w"), ensure_ascii=False, indent=2)
    json.dump({"annotation": stage2_ann}, open(s2_path, "w"), ensure_ascii=False, indent=2)

    # Summary
    for name, ann, samples in [("Stage1", stage1_ann, stage1_iou), ("Stage2", stage2_ann, stage2_iou)]:
        ious = [a["iou"] for a in ann]
        lvls = [a.get("difficulty", {}).get("level", "?") for a in ann]
        from collections import Counter
        print(f"\n{name}  n={len(ann)}  mIoU={np.mean(ious):.3f}")
        print(f"  difficulty: {dict(Counter(lvls))}")
        print(f"  IoU mean={np.mean(ious):.3f} std={np.std(ious):.3f} "
              f"min={np.min(ious):.3f} max={np.max(ious):.3f}")

    print(f"\nSaved:\n  {s1_path}\n  {s2_path}")


if __name__ == "__main__":
    main()
