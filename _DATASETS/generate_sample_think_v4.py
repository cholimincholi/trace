#!/usr/bin/env python3
"""
Generate sample-specific think annotations for AudioCapsConcat_v4 SFT data.
Each think describes acoustic properties of the target AND connects to its timestamp(s).

Handles v4 modes: single (one span), long (one long span), repeat (multiple spans).
Uses Qwen2.5-72B-Instruct via vLLM (port 8011).

Usage:
    # Test on 10 samples
    python generate_sample_think_v4.py --test 10

    # Full run on all 30k training samples
    python generate_sample_think_v4.py --all
"""
import argparse, json, os, concurrent.futures
from openai import OpenAI

MODEL_ID    = "Qwen/Qwen2.5-72B-Instruct"
API_BASE    = "http://localhost:8011/v1"
META_FILE   = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v4/metadata/train_metadata.json"
OUTPUT_FILE = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v4/sample_thinks.json"
BATCH_SIZE  = 256

SYSTEM_PROMPT = """You are an expert in acoustic perception and audio analysis.
Given an audio query and its ground-truth timestamp(s) within a longer clip, write a concise reasoning chain in 2-3 sentences that:
1. Describes the acoustic characteristics of the target sound (timbre, texture, rhythm, onset/offset) using vocabulary different from the query.
2. States that these acoustic characteristics are present at the specified time range(s) in the clip.

Rules:
- Do NOT repeat or paraphrase words from the query. Use entirely different vocabulary.
- Be specific about acoustic properties: timbre, texture, dynamics, onset characteristics.
- Naturally conclude by referencing the given timestamp(s).
- For multi-span (repeat) cases, briefly note that the same sound recurs at all listed times.
- Write in English. Be concise (under ~80 words)."""

USER_TEMPLATE_SINGLE = (
    'Query: "{query}"\n'
    'Timestamp: {start}s to {end}s (total clip duration: {total}s, mode: {mode})\n\n'
    'Describe the acoustic characteristics and note their location in the clip:'
)

USER_TEMPLATE_MULTI = (
    'Query: "{query}"\n'
    'Timestamps (the same sound recurs at all of these): {spans} (total clip duration: {total}s, mode: repeat)\n\n'
    'Describe the acoustic characteristics and note their recurring locations in the clip:'
)


def fmt_span(s, e):
    return f"{round(s, 2)}s to {round(e, 2)}s"


def make_messages(sample):
    query = sample["query"]
    total = round(sample["total_duration"], 1)
    mode = sample.get("mode", "single")
    s, e = sample["answer_start"], sample["answer_end"]

    if isinstance(s, list):
        spans = ", ".join(fmt_span(si, ei) for si, ei in zip(s, e))
        user = USER_TEMPLATE_MULTI.format(query=query, spans=spans, total=total)
    else:
        user = USER_TEMPLATE_SINGLE.format(
            query=query, start=round(s, 2), end=round(e, 2),
            total=total, mode=mode,
        )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=int, default=0, help="Run on N samples for inspection")
    parser.add_argument("--all",  action="store_true",  help="Run on all 30k samples")
    parser.add_argument("--workers", type=int, default=64, help="Concurrent requests")
    args = parser.parse_args()

    with open(META_FILE) as f:
        samples = json.load(f)
    samples = [s for s in samples if s.get("success", True)]
    print(f"Total samples: {len(samples)}")

    # Resume support
    results = {}
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE) as f:
            results = json.load(f)
        print(f"Resuming: {len(results)} already done")

    items = [s for s in samples if str(s["sample_id"]) not in results]
    print(f"Remaining: {len(items)}")

    if args.test > 0:
        items = items[:args.test]
        print(f"\n=== TEST MODE: {args.test} samples ===\n")
    elif not args.all:
        print("Use --test N or --all")
        return

    client = OpenAI(api_key="EMPTY", base_url=API_BASE)

    def call_api(sample):
        try:
            resp = client.chat.completions.create(
                model=MODEL_ID,
                messages=make_messages(sample),
                temperature=0.3,
                top_p=0.9,
                max_tokens=220,
            )
            return sample, resp.choices[0].message.content.strip()
        except Exception as ex:
            return sample, f"__ERROR__ {ex}"

    n_workers = args.workers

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
                    "mode":         sample.get("mode", "single"),
                    "think":        think,
                }
                if args.test > 0:
                    s, e = sample["answer_start"], sample["answer_end"]
                    span_str = (", ".join(f"{si:.1f}~{ei:.1f}" for si, ei in zip(s, e))
                                if isinstance(s, list) else f"{s:.1f}~{e:.1f}")
                    print(f'[{sid}] ({sample.get("mode","single")}) {sample["query"]} ({span_str}s)')
                    print(f'  → {think}')
                    print()

        if not args.test:
            with open(OUTPUT_FILE, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Saved {len(results)}/{len(samples)} "
                  f"(batch {batch_start // BATCH_SIZE + 1})", flush=True)

    if args.test:
        print(f"\n=== {len(results)} results ===")
    else:
        with open(OUTPUT_FILE, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nDone → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
