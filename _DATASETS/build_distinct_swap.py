#!/usr/bin/env python3
"""Build TAR with single-source distinct swapped in.
Take HN TAR think pool, drop its counting_distinct, add single-source distinct
(rephrased with head-noun cache for consistency), reassemble joint 10:10."""
import json, os, random, subprocess, sys
ROOT = "/home1/irteam/Qwen2Audio-GRPO/"
HN_TAR   = ROOT + "_DATASETS/Fair_TAR_100k/sft_mcq_hn_train_think.json"
SS_DIST  = ROOT + "_DATASETS/Distinct_SingleSrc/sft_mcq_v2_train_think.json"
CACHE    = ROOT + "_DATASETS/paraphrase_cache_v5_headnoun.json"
SS_DIST_R= ROOT + "_DATASETS/Distinct_SingleSrc/sft_mcq_distinct_rephrased.json"
TAG_META = ROOT + "_DATASETS/Fair_TAG_100k/metadata/train_metadata.json"
OUT_TAR  = ROOT + "_DATASETS/Fair_TAR_100k/sft_ssdist_rephrased.json"
JOINT    = ROOT + "_DATASETS/Fair_nested/joint_tag10_tar10_ssdist.json"

def absp(p): return p if p.startswith("/") else ROOT + p.lstrip("./")

# 1) rephrase single-source distinct timelines (head-noun cache)
ss = json.load(open(SS_DIST))["annotation"]
ss = [x for x in ss if x["subtask"] == "counting_distinct"]
json.dump({"annotation": ss}, open(SS_DIST+".distinly", "w"), ensure_ascii=False)
subprocess.run([sys.executable, ROOT+"_DATASETS/rebuild_joint_with_paraphrase.py",
    "--joint", SS_DIST+".distinly", "--cache", CACHE, "--output", SS_DIST_R], check=True)
ss_r = json.load(open(SS_DIST_R))["annotation"]
print(f"single-source distinct (rephrased): {len(ss_r)}")

# 2) HN TAR minus its counting_distinct
hn = json.load(open(HN_TAR))["annotation"]
hn_keep = [x for x in hn if x["subtask"] != "counting_distinct"]
print(f"HN TAR: {len(hn)} -> drop distinct -> {len(hn_keep)}")

# 3) new TAR pool = kept + single-source distinct
tar = hn_keep + ss_r
for x in tar: x["path"] = absp(x["path"])
random.Random(42).shuffle(tar)
json.dump({"annotation": tar}, open(OUT_TAR, "w"), ensure_ascii=False)
from collections import Counter
print(f"new TAR pool: {len(tar)}  {dict(Counter(x['subtask'] for x in tar))}")

# 4) TAG pool + assemble joint 10k:10k
a = json.load(open(TAG_META)); a = a["annotation"] if isinstance(a, dict) else a
ok = [x for x in a if x.get("success")]
def conv(x):
    spans = x["target_spans"]
    Q = (f"Find ALL moments when '{x['query']}' occurs." if len(spans) > 1
         else f"Find the moment when '{x['query']}' occurs.")
    ans = ", ".join(f"{s:.3f} to {e:.3f}" for s, e in spans)
    return {"recipe_id": x["sample_id"], "task": "grounding", "subtask": "amr",
            "is_negative": False, "path": absp(x["audio_path"]),
            "total_duration": x["total_duration"], "Q": Q,
            "text": f"<answer>{ans}</answer>", "mode": x.get("mode")}
tag = [conv(x) for x in ok]; random.Random(42).shuffle(tag)
K = 10000
tg, tr = tag[:K], tar[:K]
joint = tg + tr; random.Random(110).shuffle(joint)
json.dump({"annotation": joint}, open(JOINT, "w"), ensure_ascii=False)
print(f"joint: TAG {len(tg)} + TAR {len(tr)} = {len(joint)}")
print(f"  TAR subtask in joint: {dict(Counter(x['subtask'] for x in tr))}")
print(f"wrote {JOINT}")
