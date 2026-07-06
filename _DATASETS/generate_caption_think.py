#!/usr/bin/env python3
"""
Generate perceptual think descriptions for AudioCaps captions.
Uses Qwen2.5-72B-Instruct via vLLM (tensor_parallel across GPUs 0-3).

Usage:
    # Test on 20 samples
    python generate_caption_think.py --test 20

    # Full run on all unique target captions
    python generate_caption_think.py --all
"""
import argparse, json, os
from pathlib import Path
from openai import OpenAI

MODEL_ID    = "Qwen/Qwen2.5-72B-Instruct"
API_BASE    = "http://localhost:8010/v1"
META_FILE   = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v3/metadata/train_metadata.json"
OUTPUT_FILE = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v3/caption_thinks.json"
BATCH_SIZE  = 256

SYSTEM_PROMPT = """You are an expert in acoustic perception and audio analysis.
Given an audio caption, describe the perceptual and acoustic characteristics of that sound in 2-3 sentences.

Rules:
- Do NOT repeat or paraphrase words from the caption. Use entirely different vocabulary to describe the sound.
- Describe only what can be inferred from the caption — do NOT add details not present (e.g., location, cause, context).
- Focus on: timbre/texture, rhythm/pattern, dynamics, onset and offset characteristics.
- Write in English. Be concise and specific."""

USER_TEMPLATE = "Caption: \"{caption}\"\n\nDescribe the acoustic characteristics of this sound without using any words from the caption:"


def build_unique_captions(meta_file):
    with open(meta_file) as f:
        samples = json.load(f)
    seen = {}
    for s in samples:
        aid = s["target_info"]["audiocap_id"]
        if aid not in seen:
            seen[aid] = s["query"]
    return seen   # {audiocap_id: caption}


def make_messages(caption):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": USER_TEMPLATE.format(caption=caption)},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test",    type=int, default=0,  help="Run on N samples for inspection")
    parser.add_argument("--all",     action="store_true",  help="Run on all unique captions")
    parser.add_argument("--tp",      type=int, default=4,  help="Tensor parallel size (unused, kept for compat)")
    args = parser.parse_args()

    id2caption = build_unique_captions(META_FILE)
    print(f"Unique target clips: {len(id2caption)}")

    # Load existing results for resume
    results = {}
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE) as f:
            results = json.load(f)
        print(f"Resuming: {len(results)} already done")

    items = [(aid, cap) for aid, cap in id2caption.items()
             if str(aid) not in results]

    if args.test > 0:
        items = items[:args.test]
        print(f"\n=== TEST MODE: {args.test} samples ===\n")
    elif not args.all:
        print("Use --test N or --all")
        return

    import concurrent.futures

    client = OpenAI(api_key="EMPTY", base_url=API_BASE)

    def call_api(aid_cap):
        aid, cap = aid_cap
        resp = client.chat.completions.create(
            model=MODEL_ID,
            messages=make_messages(cap),
            temperature=0.3,
            top_p=0.9,
            max_tokens=200,
        )
        return aid, cap, resp.choices[0].message.content.strip()

    n_workers = 32

    for batch_start in range(0, len(items), BATCH_SIZE):
        batch = items[batch_start : batch_start + BATCH_SIZE]

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(call_api, item): item for item in batch}
            for fut in concurrent.futures.as_completed(futures):
                aid, cap, think = fut.result()
                results[str(aid)] = {"caption": cap, "think": think}
                if args.test > 0:
                    print(f"[{aid}] {cap}")
                    print(f"  → {think}")
                    print()

        if not args.test:
            with open(OUTPUT_FILE, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Saved {len(results)}/{len(id2caption)} "
                  f"(batch {batch_start//BATCH_SIZE + 1})")

    if args.test:
        print(f"\n=== {len(results)} results ===")
    else:
        with open(OUTPUT_FILE, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nDone → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
