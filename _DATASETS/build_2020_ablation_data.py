#!/usr/bin/env python3
"""Derive 20:20 (40k) ablation SFT datasets from joint_tag20_tar20_40k.json:
   nothink40k, freecot40k, tagonly20k, taronly20k — mirroring the 10:10 recipe."""
import json, re, random, sys
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO/_DATASETS")
from build_freecot_think import convert_item
ND="/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Fair_nested/"
J=json.load(open(ND+"joint_tag20_tar20_40k.json"))
items=J["annotation"] if isinstance(J,dict) and "annotation" in J else J
print("joint40k:", len(items))

# 1) NOTHINK: strip <think>...</think> (keep <answer>)
def strip_think(t):
    return re.sub(r"<think>.*?</think>\s*", "", t, flags=re.S).strip()
nt=[{**x, "text": strip_think(x["text"])} for x in items]
json.dump({"annotation": nt}, open(ND+"joint_tag20_tar20_1to1_nothink.json","w"), ensure_ascii=False)
print("nothink40k:", len(nt), "| sample:", repr(nt[ [i for i,x in enumerate(nt) if str(x['task']).startswith('reason')][0] ]["text"][:80]))

# 2) FREECOT: convert via build_freecot_think.convert_item
from collections import Counter
fc=[]; st=Counter()
for x in items:
    new,status=convert_item(x); st[status]+=1; fc.append(new)
json.dump({"annotation": fc}, open(ND+"joint_tag20_tar20_1to1_freecot.json","w"), ensure_ascii=False)
print("freecot40k:", len(fc), "status:", dict(st))

# 3/4) split by task -> tagonly20k / taronly20k
tag=[x for x in items if x.get("task")=="grounding"]
tar=[x for x in items if str(x.get("task","")).startswith("reason")]
random.Random(42).shuffle(tag); random.Random(42).shuffle(tar)
json.dump({"annotation": tag[:20000]}, open(ND+"tagonly_20k.json","w"), ensure_ascii=False)
json.dump({"annotation": tar[:20000]}, open(ND+"taronly_20k.json","w"), ensure_ascii=False)
print("tagonly20k:", len(tag[:20000]), "| taronly20k:", len(tar[:20000]))
