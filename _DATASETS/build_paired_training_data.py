#!/usr/bin/env python3
"""
Build SFT (10k) + GRPO (5k) JSONs for each set (Easy / Confusable) of
AudioCapsConcat_Paired.

For each set:
  - SFT 10k: full timeline-think + rationale embedded (for cold-start SFT)
  - GRPO 5k: timeline-only think (for GRPO reward calc, no rationale needed)
  - No leak between SFT and GRPO subsets

Output:
  AudioCapsConcat_Paired/
    sft_easy_10k.json
    grpo_easy_5k.json
    sft_confusable_10k.json
    grpo_confusable_5k.json
"""
import json, os, random, re
from collections import Counter


ROOT = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_Paired"
AUDIO_ROOT = "/home1/irteam/Qwen2Audio-GRPO"

THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)


def build_sft_text(sample, thinks_entry):
    """SFT text: full <think>timeline + rationale</think><answer>X to Y</answer>."""
    ans_s, ans_e = sample["answer_start"], sample["answer_end"]
    if isinstance(ans_s, list):
        ans_s, ans_e = ans_s[0], ans_e[0]
    # Extract think body (already includes timeline + rationale from annotation)
    m = THINK_RE.search(thinks_entry["think"])
    if not m:
        return None
    body = m.group(1).strip()
    return f"<think>\n{body}\n</think>\n<answer>{round(ans_s, 3)} to {round(ans_e, 3)}</answer>"


def build_grpo_text(sample):
    """GRPO text: timeline-only <think> + <answer>. Rationale not needed (GT for reward)."""
    target_cap = sample["query"]
    d_caps = [d.get("caption", "(unknown)") for d in sample.get("distractor_info", [])]
    layout = sample.get("event_layout", [])
    if not layout:
        return None
    ans_s, ans_e = sample["answer_start"], sample["answer_end"]
    if isinstance(ans_s, list):
        ans_s, ans_e = ans_s[0], ans_e[0]
    lines = []
    for ev in sorted(layout, key=lambda e: e["start"]):
        s, e = ev["start"], ev["end"]
        if ev["tag"] == "t":
            cap = target_cap
        else:
            idx = ev["idx"]
            cap = d_caps[idx] if idx < len(d_caps) else "(unknown)"
        lines.append(f"{s:.1f}-{e:.1f}s: {cap}.")
    body = "\n".join(lines)
    return f"<think>\n{body}\n</think>\n<answer>{round(ans_s, 3)} to {round(ans_e, 3)}</answer>"


def build_item(sample, text):
    audio_path = sample.get("audio_path", "")
    if not audio_path.startswith("/"):
        audio_path = os.path.join(AUDIO_ROOT, audio_path)
    return {
        "recipe_id":      sample["sample_id"],
        "task":           "grounding",
        "is_negative":    False,
        "path":           audio_path,
        "total_duration": float(sample["total_duration"]),
        "Q":              f"Find the moment when '{sample['query']}' occurs.",
        "text":           text,
        "mode":           sample.get("mode", "single"),
        "difficulty":     sample["difficulty"],
    }


def process_set(set_name, meta_path, thinks_path, sft_n, grpo_n, seed):
    print(f"\n=== {set_name} ===")
    meta = json.load(open(meta_path))
    thinks = json.load(open(thinks_path))
    meta_dict = {s["sample_id"]: s for s in meta}
    valid_ids = [sid for sid, v in thinks.items() if v.get("valid") and sid in meta_dict]
    print(f"  Valid: {len(valid_ids)}")

    random.seed(seed)
    random.shuffle(valid_ids)

    sft_ids = valid_ids[:sft_n]
    grpo_ids = valid_ids[sft_n:sft_n + grpo_n]
    assert len(set(sft_ids) & set(grpo_ids)) == 0, "leak detected"
    print(f"  SFT: {len(sft_ids)}, GRPO: {len(grpo_ids)} (no leak)")

    # Build SFT
    sft_data = []
    for sid in sft_ids:
        s = meta_dict[sid]
        t = thinks[sid]
        text = build_sft_text(s, t)
        if text:
            sft_data.append(build_item(s, text))
    sft_path = f"{ROOT}/sft_{set_name}_{sft_n//1000}k.json"
    with open(sft_path, "w") as f:
        json.dump({"annotation": sft_data}, f, indent=2, ensure_ascii=False)
    print(f"  Saved SFT: {len(sft_data)} → {sft_path}")

    # Build GRPO
    grpo_data = []
    for sid in grpo_ids:
        s = meta_dict[sid]
        text = build_grpo_text(s)
        if text:
            grpo_data.append(build_item(s, text))
    grpo_path = f"{ROOT}/grpo_{set_name}_{grpo_n//1000}k.json"
    with open(grpo_path, "w") as f:
        json.dump({"annotation": grpo_data}, f, indent=2, ensure_ascii=False)
    print(f"  Saved GRPO: {len(grpo_data)} → {grpo_path}")

    # Difficulty dist within set
    diff_sft = Counter(d["difficulty"].get("level", "?") for d in sft_data)
    diff_grpo = Counter(d["difficulty"].get("level", "?") for d in grpo_data)
    print(f"  SFT difficulty: {dict(diff_sft)}")
    print(f"  GRPO difficulty: {dict(diff_grpo)}")


process_set("easy",
            f"{ROOT}/metadata/easy_metadata.json",
            f"{ROOT}/timeline_thinks_easy.json",
            sft_n=10000, grpo_n=5000, seed=42)

process_set("confusable",
            f"{ROOT}/metadata/confusable_metadata.json",
            f"{ROOT}/timeline_thinks_confusable.json",
            sft_n=10000, grpo_n=5000, seed=43)

print("\n=== ALL DATA BUILT ===")
