#!/usr/bin/env python3
"""Build 1:1 scale points 20:20(40k) and 30:30(60k) for the SFT-scale experiment.

Sources (canonical untouched):
  TAG: Fair_nested/tag_30k.json            (seed-42 nested prefix pool)
  TAR: Fair_nested/joint_tag10_tar50.json  (extract 50k reasoning samples)
Writes NEW files only:
  joint_tag20_tar20_40k.json, joint_tag30_tar30_60k.json
"""
import json, random

OUT = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Fair_nested"

tag = json.load(open(f"{OUT}/tag_30k.json"))["annotation"]          # 30k TAG (nested)
tar = [x for x in json.load(open(f"{OUT}/joint_tag10_tar50.json"))["annotation"]
       if x.get("task") != "grounding"]                            # 50k TAR
random.Random(42).shuffle(tar)                                      # representative prefix

for s in (20, 30):
    k = s * 1000
    tg, tr = tag[:k], tar[:k]
    assert len(tg) == k and len(tr) == k, f"pool too small for {s}k: {len(tg)},{len(tr)}"
    joint = tg + tr
    random.Random(100 + s).shuffle(joint)
    path = f"{OUT}/joint_tag{s}_tar{s}_{2*s}k.json"
    json.dump({"annotation": joint}, open(path, "w"), ensure_ascii=False)
    from collections import Counter
    sub = Counter(x.get("subtask") for x in tr)
    print(f"{s}:{s} -> {path}  TAG {len(tg)} + TAR {len(tr)} = {len(joint)} | TAR {dict(sub)}")
print("done")
