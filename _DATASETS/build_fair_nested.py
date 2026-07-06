#!/usr/bin/env python3
"""Build NESTED Fair joint datasets from the Fair 100k pools.

Shuffle each pool ONCE (fixed seed) then take prefixes, so the smaller sets are
strict subsets of the larger ones: tag_5k ⊂ tag_10k ⊂ tag_15k ⊂ tag_30k ⊂ tag_50k
(same for TAR). joint_{s} = tag_{s}k + tar_{s}k (think + nothink).
"""
import json, os, random

random.seed(42)
ROOT = "/home1/irteam/Qwen2Audio-GRPO/"
OUT = ROOT + "_DATASETS/Fair_nested"
TAG_META = ROOT + "_DATASETS/Fair_TAG_100k/metadata/train_metadata.json"
TAR_THINK = ROOT + "_DATASETS/Fair_TAR_100k/sft_rephrased.json"
TAR_NOTHINK = ROOT + "_DATASETS/Fair_TAR_100k/sft_mcq_v2_train_nothink.json"
SIZES = [5, 10, 15, 30, 50]

os.makedirs(OUT, exist_ok=True)


def absp(p):
    return p if p.startswith("/") else ROOT + p.lstrip("./")


# ── TAG grounding pool ──
a = json.load(open(TAG_META))
a = a["annotation"] if isinstance(a, dict) else a
ok = [x for x in a if x.get("success")]


def conv(x):
    spans = x["target_spans"]
    Q = (f"Find ALL moments when '{x['query']}' occurs." if len(spans) > 1
         else f"Find the moment when '{x['query']}' occurs.")
    ans = ", ".join(f"{s:.3f} to {e:.3f}" for s, e in spans)
    return {"recipe_id": x["sample_id"], "task": "grounding", "subtask": "amr",
            "is_negative": False, "path": absp(x["audio_path"]),
            "total_duration": x["total_duration"],
            "Q": Q, "text": f"<answer>{ans}</answer>", "mode": x.get("mode")}


tag = [conv(x) for x in ok]
random.shuffle(tag)

# ── TAR reasoning pool (think) ──
tar = json.load(open(TAR_THINK))["annotation"]
for x in tar:
    x["path"] = absp(x["path"])
random.shuffle(tar)

# nothink lookup by recipe_id
tar_nt = {x["recipe_id"]: x for x in json.load(open(TAR_NOTHINK))["annotation"]}

max_s = max(SIZES) * 1000
print(f"pools: TAG {len(tag)} | TAR {len(tar)} | need {max_s} each")
assert len(tag) >= max_s and len(tar) >= max_s, "pool smaller than 50k — raise n_samples"

from collections import Counter
for s in SIZES:
    k = s * 1000
    tg = tag[:k]
    tr = tar[:k]
    json.dump({"annotation": tg}, open(f"{OUT}/tag_{s}k.json", "w"), ensure_ascii=False)
    json.dump({"annotation": tr}, open(f"{OUT}/tar_{s}k.json", "w"), ensure_ascii=False)
    # think joint
    joint = tg + tr
    random.Random(100 + s).shuffle(joint)
    json.dump({"annotation": joint},
              open(f"{OUT}/joint_tag{s}_tar{s}_{2*s}k.json", "w"), ensure_ascii=False)
    # nothink joint (TAR answer-only; TAG already answer-only)
    tr_nt = [dict(tar_nt[x["recipe_id"]], path=absp(tar_nt[x["recipe_id"]]["path"]))
             for x in tr if x["recipe_id"] in tar_nt]
    joint_nt = tg + tr_nt
    random.Random(200 + s).shuffle(joint_nt)
    json.dump({"annotation": joint_nt},
              open(f"{OUT}/joint_tag{s}_tar{s}_{2*s}k_nothink.json", "w"), ensure_ascii=False)
    sub = Counter(x.get("subtask") for x in tr)
    print(f"{s}k: TAG {len(tg)} + TAR {len(tr)} = {len(joint)} | TAR subtask {dict(sub)}")

# ── Ratio sweep: TAR fixed at 10k, TAG varies (1:1, 1.5:1, 3:1, 5:1) ──
# TAG nested (10⊂15⊂30⊂50), TAR identical 10k → only added TAG differs.
print("\n=== ratio sweep (TAR fixed 10k) ===")
tar10 = tar[:10000]
tar10_nt = [dict(tar_nt[x["recipe_id"]], path=absp(tar_nt[x["recipe_id"]]["path"]))
            for x in tar10 if x["recipe_id"] in tar_nt]
for tg_s, ratio in [(10, "1to1"), (15, "1p5to1"), (30, "3to1"), (50, "5to1")]:
    tg = tag[:tg_s * 1000]
    joint = tg + tar10
    random.Random(300 + tg_s).shuffle(joint)
    json.dump({"annotation": joint},
              open(f"{OUT}/joint_tag{tg_s}_tar10_{ratio}.json", "w"), ensure_ascii=False)
    joint_nt = tg + tar10_nt
    random.Random(400 + tg_s).shuffle(joint_nt)
    json.dump({"annotation": joint_nt},
              open(f"{OUT}/joint_tag{tg_s}_tar10_{ratio}_nothink.json", "w"), ensure_ascii=False)
    print(f"  {ratio}: TAG {len(tg)} + TAR {len(tar10)} = {len(joint)}")

print(f"\ndone -> {OUT}/ (matched 5 + ratio-sweep 4 [+nothink], nested)")
