#!/usr/bin/env python3
"""Build head-noun(HN) Fair lineage: reannotate TAR (with duration_value) ->
apply HN paraphrase cache -> assemble joint tag10_tar10. Non-destructive
(new files only; canonical Fair_nested/joint_tag10_tar10_1to1.json untouched)."""
import json, os, random, hashlib, re, sys
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO/_DATASETS")
import reannotate_to_mcq_v2 as R

ROOT = "/home1/irteam/Qwen2Audio-GRPO/"
TAR_META   = ROOT + "_DATASETS/Fair_TAR_100k/metadata/train_metadata.json"
TAG_META   = ROOT + "_DATASETS/Fair_TAG_100k/metadata/train_metadata.json"
CACHE      = ROOT + "_DATASETS/paraphrase_cache_v5_headnoun.json"
TAR_THINK  = ROOT + "_DATASETS/Fair_TAR_100k/sft_mcq_hn_train_think.json"
TAR_NOTHK  = ROOT + "_DATASETS/Fair_TAR_100k/sft_mcq_hn_train_nothink.json"
TAR_REPH   = ROOT + "_DATASETS/Fair_TAR_100k/sft_hn_rephrased.json"
OUT_DIR    = ROOT + "_DATASETS/Fair_nested"
JOINT      = f"{OUT_DIR}/joint_tag10_tar10_hn.json"
JOINT_NT   = f"{OUT_DIR}/joint_tag10_tar10_hn_nothink.json"

def absp(p): return p if p.startswith("/") else ROOT + p.lstrip("./")

# ── 1) reannotate TAR metadata -> MCQ (think+nothink), now incl. duration_value
print("[1] reannotate TAR metadata -> MCQ (with duration_value)")
pool = R.load_external_pool()
R.reannotate(TAR_META, TAR_THINK, TAR_NOTHK, pool)

# ── 2) apply HN paraphrase cache to timelines (think only)
print("[2] apply head-noun paraphrase cache to TAR timelines")
import subprocess
subprocess.run([sys.executable,
    ROOT + "_DATASETS/rebuild_joint_with_paraphrase.py",
    "--joint", TAR_THINK, "--cache", CACHE, "--output", TAR_REPH], check=True)

# ── 3) TAG grounding pool
print("[3] build TAG pool + assemble joint 10k:10k")
a = json.load(open(TAG_META)); a = a["annotation"] if isinstance(a, dict) else a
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
random.Random(42).shuffle(tag)

tar = json.load(open(TAR_REPH))["annotation"]
for x in tar: x["path"] = absp(x["path"])
random.Random(42).shuffle(tar)
tar_nt = {x["recipe_id"]: x for x in json.load(open(TAR_NOTHK))["annotation"]}

K = 10000
assert len(tag) >= K and len(tar) >= K, f"pool too small: TAG {len(tag)} TAR {len(tar)}"
tg, tr = tag[:K], tar[:K]
joint = tg + tr; random.Random(110).shuffle(joint)
json.dump({"annotation": joint}, open(JOINT, "w"), ensure_ascii=False)
tr_nt = [dict(tar_nt[x["recipe_id"]], path=absp(tar_nt[x["recipe_id"]]["path"]))
         for x in tr if x["recipe_id"] in tar_nt]
joint_nt = tg + tr_nt; random.Random(210).shuffle(joint_nt)
json.dump({"annotation": joint_nt}, open(JOINT_NT, "w"), ensure_ascii=False)

from collections import Counter
print(f"\nTAG {len(tg)} + TAR {len(tr)} = {len(joint)}")
print("TAR subtask:", dict(Counter(x.get("subtask") for x in tr)))
print(f"wrote {JOINT}")
print(f"wrote {JOINT_NT}")
