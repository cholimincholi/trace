#!/usr/bin/env python3
"""
Generate sample-specific think annotations for Hard-AMR training.
Each think describes acoustic properties of the target AND connects to its timestamp.

Uses Qwen2.5-72B-Instruct via vLLM on specified GPUs.

Usage:
    # Test on 10 samples
    python generate_sample_think.py --test 10

    # Full run on all 30k training samples
    python generate_sample_think.py --all
"""
import argparse, json, os, concurrent.futures
from openai import OpenAI

MODEL_ID    = "Qwen/Qwen2.5-72B-Instruct"
API_BASE    = "http://localhost:8011/v1"
META_FILE   = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v3/metadata/train_metadata.json"
OUTPUT_FILE = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v3/sample_thinks.json"
BATCH_SIZE  = 256

SYSTEM_PROMPT = """You are an expert in acoustic perception and audio analysis.
Given an audio query and its ground-truth timestamp within a longer clip, write a concise reasoning chain in 2-3 sentences that:
1. Describes the acoustic characteristics of the target sound (timbre, texture, rhythm, onset/offset) using vocabulary different from the query.
2. States that these acoustic characteristics are present at the specified time range in the clip.

Rules:
- Do NOT repeat or paraphrase words from the query. Use entirely different vocabulary.
- Be specific about acoustic properties: timbre, texture, dynamics, onset characteristics.
- Naturally conclude by referencing the given timestamp.
- Write in English. Be concise."""

USER_TEMPLATE = (
    'Query: "{query}"\n'
    'Timestamp: {start}s to {end}s (total clip duration: {total}s)\n\n'
    'Describe the acoustic characteristics and note their location in the clip:'
)


def load_samples(meta_file):
    with open(meta_file) as f:
        return json.load(f)


def make_messages(sample):
    user = USER_TEMPLATE.format(
        query=sample["query"],
        start=round(sample["answer_start"], 2),
        end=round(sample["answer_end"], 2),
        total=round(sample["total_duration"], 1),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=int, default=0, help="Run on N samples for inspection")
    parser.add_argument("--all",  action="store_true",  help="Run on all 30k samples")
    args = parser.parse_args()

    samples = load_samples(META_FILE)
    print(f"Total samples: {len(samples)}")

    # Resume support
    results = {}
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE) as f:
            results = json.load(f)
        print(f"Resuming: {len(results)} already done")

    items = [s for s in samples if str(s["sample_id"]) not in results]

    if args.test > 0:
        items = items[:args.test]
        print(f"\n=== TEST MODE: {args.test} samples ===\n")
    elif not args.all:
        print("Use --test N or --all")
        return

    client = OpenAI(api_key="EMPTY", base_url=API_BASE)

    def call_api(sample):
        resp = client.chat.completions.create(
            model=MODEL_ID,
            messages=make_messages(sample),
            temperature=0.3,
            top_p=0.9,
            max_tokens=200,
        )
        return sample, resp.choices[0].message.content.strip()

    n_workers = 32

    for batch_start in range(0, len(items), BATCH_SIZE):
        batch = items[batch_start : batch_start + BATCH_SIZE]

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(call_api, s): s for s in batch}
            for fut in concurrent.futures.as_completed(futures):
                sample, think = fut.result()
                sid = str(sample["sample_id"])
                results[sid] = {
                    "query":        sample["query"],
                    "answer_start": sample["answer_start"],
                    "answer_end":   sample["answer_end"],
                    "think":        think,
                }
                if args.test > 0:
                    print(f'[{sid}] {sample["query"]} ({sample["answer_start"]:.1f}~{sample["answer_end"]:.1f}s)')
                    print(f'  → {think}')
                    print()

        if not args.test:
            with open(OUTPUT_FILE, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Saved {len(results)}/{len(samples)} "
                  f"(batch {batch_start // BATCH_SIZE + 1})")

    if args.test:
        print(f"\n=== {len(results)} results ===")
    else:
        with open(OUTPUT_FILE, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nDone → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
