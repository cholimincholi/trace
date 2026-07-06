#!/usr/bin/env python3
"""Merge: TAG 30k (Fair grounding) + TAR 10k (Fair sequential reasoning, rephrased)
         + POLY 10k (Polyphonic_mmau, MMAU-targeted overlapping reasoning) -> 50k.

Same conventions as run_fair_pipeline.sh merge step. POLY is already in final
Q/text/path schema (absolute paths) so it merges directly.
"""
import json, random

random.seed(42)
ROOT = "/home1/irteam/Qwen2Audio-GRPO/"


def absp(p):
    return p if p.startswith("/") else ROOT + p.lstrip("./")


# --- TAG 30k (grounding) ---
a = json.load(open(ROOT + "_DATASETS/Fair_TAG_30k/metadata/train_metadata.json"))
a = a["annotation"] if isinstance(a, dict) else a
ok = [x for x in a if x.get("success")]
random.shuffle(ok)


def conv(x):
    spans = x["target_spans"]
    Q = (f"Find ALL moments when '{x['query']}' occurs." if len(spans) > 1
         else f"Find the moment when '{x['query']}' occurs.")
    ans = ", ".join(f"{s:.3f} to {e:.3f}" for s, e in spans)
    return {"recipe_id": x["sample_id"], "task": "grounding", "subtask": "amr",
            "is_negative": False, "path": absp(x["audio_path"]),
            "total_duration": x["total_duration"],
            "Q": Q, "text": f"<answer>{ans}</answer>", "mode": x.get("mode")}


tag = [conv(x) for x in ok[:30000]]

# --- TAR 10k (sequential reasoning, rephrased) ---
tar = json.load(open(ROOT + "_DATASETS/Fair_TAR_30k/sft_rephrased.json"))["annotation"]
random.shuffle(tar)
for x in tar:
    x["path"] = absp(x["path"])
tar = tar[:10000]

# --- POLY 10k (MMAU-targeted overlapping reasoning) ---
poly = json.load(open(ROOT + "_DATASETS/Polyphonic_mmau_10k/train_poly_mmau_10k.json"))["annotation"]
for x in poly:
    x["path"] = absp(x["path"])

joint = tag + tar + poly
random.shuffle(joint)
out = ROOT + "_DATASETS/Fair_TAG30_TAR10_POLY10_50k.json"
json.dump({"annotation": joint}, open(out, "w"), ensure_ascii=False)
print(f"TAG {len(tag)} + TAR {len(tar)} + POLY {len(poly)} = {len(joint)} -> {out}")
from collections import Counter
print("task dist:", dict(Counter(x.get("task") for x in joint)))
