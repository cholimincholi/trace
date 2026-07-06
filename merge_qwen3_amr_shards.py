"""Merge sharded Qwen3-Omni AMR results into single per-benchmark JSON + recompute metrics."""
import json, os
import numpy as np

OUT_BASE = "/home1/irteam/Qwen2Audio-GRPO/eval_results/baseline_qwen3omni"


def merge(bench):
    shards = sorted(f for f in os.listdir(OUT_BASE) if f.startswith(f"{bench}_shard") and f.endswith(".json"))
    if not shards:
        return None
    all_results = []
    for s in shards:
        d = json.load(open(os.path.join(OUT_BASE, s)))
        all_results.extend(d.get("results", []))
    ious = [r['iou'] for r in all_results]
    metrics = {
        "mIoU": float(np.mean(ious)) if ious else 0.0,
        "n": len(ious),
        "R@0.3": float(np.mean([i >= 0.3 for i in ious])) if ious else 0,
        "R@0.5": float(np.mean([i >= 0.5 for i in ious])) if ious else 0,
        "R@0.7": float(np.mean([i >= 0.7 for i in ious])) if ious else 0,
    }
    out = {"metrics": metrics, "results": all_results}
    json.dump(out, open(os.path.join(OUT_BASE, f"{bench}.json"), 'w'), indent=2)
    return metrics


def main():
    for bench in ("cm", "unav", "tut"):
        m = merge(bench)
        if m is None:
            print(f"{bench}: no shards yet")
            continue
        print(f"{bench}: n={m['n']}, mIoU={m['mIoU']:.4f}, R@0.3={m['R@0.3']:.4f}, R@0.5={m['R@0.5']:.4f}, R@0.7={m['R@0.7']:.4f}")


if __name__ == "__main__":
    main()
