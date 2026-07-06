#!/usr/bin/env python3
"""
Generate timeline-think annotations for AudioCapsConcat_v5 (DESIGN B: caption-only).

Timeline content = captions VERBATIM from metadata (target + distractor).
72B's only job = compose ONE selection-rationale sentence that picks the target
and contrasts it against the most acoustically similar distractor.
NO invented perceptual attributes.

Output format:
  <think>
  {start}-{end}s: {caption}.
  {start}-{end}s: {caption}.
  ...
  {1 selection-rationale sentence from 72B}
  </think>
  <answer>{target_start} to {target_end}</answer>

Usage:
    python generate_timeline_think_v5.py \\
      --meta_file _DATASETS/AudioCapsConcat_v5/metadata/train_2k_cold_start.json \\
      --output_file _DATASETS/AudioCapsConcat_v5/timeline_thinks_2k.json \\
      --test 20            # test mode
    python generate_timeline_think_v5.py --meta_file ... --output_file ... --all
"""
import argparse, json, os, concurrent.futures, re
from openai import OpenAI

MODEL_ID  = "Qwen/Qwen2.5-72B-Instruct"
API_BASE  = "http://localhost:8011/v1"
BATCH_SIZE = 256

SYSTEM_PROMPT = """You explain why a target segment matches a query in an audio timeline.

You are given a query, a chronological timeline of audio segments with verbatim captions, and the target segment's time range.

Write 1-2 sentences explaining why the target segment best matches the query. You may briefly reference other segments if useful for contrast. Use plain natural language. Mention the target time range. Use only content from the captions provided (no invented acoustic terms)."""

USER_TEMPLATE = """Query: "{query}"

Timeline:
{timeline_lines}

Target time: {target_marker}

Explain why the target matches the query."""


def event_lines(sample):
    """Build chronological timeline with verbatim captions (no audio_sim, no ★)."""
    layout = sample.get("event_layout", [])
    if not layout:
        return None, None

    target_cap = sample["query"]
    d_info = sample.get("distractor_info", [])
    d_caps = [d["caption"] for d in d_info]

    sorted_layout = sorted(layout, key=lambda e: e["start"])

    lines = []
    target_ranges = []
    for ev in sorted_layout:
        s, e = ev["start"], ev["end"]
        if ev["tag"] == "t":
            cap = target_cap
            target_ranges.append(f"{s:.1f}-{e:.1f}s")
        else:
            idx = ev["idx"]
            cap = d_caps[idx] if idx < len(d_caps) else "(unknown sound)"
        lines.append(f"  {s:.1f}-{e:.1f}s: {cap}")

    timeline_lines = "\n".join(lines)
    target_marker = ", ".join(target_ranges) if target_ranges else "(none)"
    return timeline_lines, target_marker


def build_think(sample, rationale):
    """Compose final <think>...</think> body."""
    layout = sample.get("event_layout", [])
    target_cap = sample["query"]
    d_caps = [d["caption"] for d in sample.get("distractor_info", [])]
    sorted_layout = sorted(layout, key=lambda e: e["start"])

    body_lines = []
    for ev in sorted_layout:
        s, e = ev["start"], ev["end"]
        if ev["tag"] == "t":
            cap = target_cap
        else:
            idx = ev["idx"]
            cap = d_caps[idx] if idx < len(d_caps) else "(unknown sound)"
        body_lines.append(f"{s:.1f}-{e:.1f}s: {cap}.")

    body = "\n".join(body_lines)
    return f"<think>\n{body}\n{rationale.strip()}\n</think>"


# Light sanity check — relaxed for free-form reasoning
def validate_rationale(text):
    if not text or len(text.strip()) < 15:
        return False, "empty/too short"
    # Should mention a timestamp range — flexible patterns:
    # "12.1-14.9s" / "12.1 to 14.9 seconds" / "12-15 s" / "from 12 to 15"
    has_ts = (
        re.search(r"\d+(?:\.\d+)?\s*[-–]\s*\d+(?:\.\d+)?\s*s", text)
        or re.search(r"\d+(?:\.\d+)?\s*(?:to|and|–|-)\s*\d+(?:\.\d+)?\s*(?:s|sec|seconds?)", text, re.IGNORECASE)
        or re.search(r"from\s+\d+(?:\.\d+)?\s*(?:to|–|-)\s*\d+(?:\.\d+)?", text, re.IGNORECASE)
    )
    if not has_ts:
        return False, "no timestamp range in rationale"
    if len(text.split()) > 80:
        return False, f"too long ({len(text.split())} words)"
    return True, "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=int, default=0)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--meta_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--difficulty_filter", default="medium,hard")
    args = parser.parse_args()

    with open(args.meta_file) as f:
        samples = json.load(f)
    if isinstance(samples, dict) and "annotation" in samples:
        samples = samples["annotation"]
    samples = [s for s in samples if s.get("success", True)]
    print(f"Total samples: {len(samples)}")

    if args.difficulty_filter != "all":
        levels = set(args.difficulty_filter.split(","))
        samples = [s for s in samples if s.get("difficulty", {}).get("level") in levels]
        print(f"After difficulty filter ({args.difficulty_filter}): {len(samples)}")

    results = {}
    if os.path.exists(args.output_file):
        with open(args.output_file) as f:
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
        timeline_lines, target_marker = event_lines(sample)
        if timeline_lines is None:
            return sample, "__ERROR__ no event_layout", None
        user_msg = USER_TEMPLATE.format(
            query=sample["query"],
            timeline_lines=timeline_lines,
            target_marker=target_marker,
        )
        try:
            resp = client.chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_msg},
                ],
                temperature=0.3,
                top_p=0.9,
                max_tokens=120,
            )
            return sample, resp.choices[0].message.content.strip(), user_msg
        except Exception as ex:
            return sample, f"__ERROR__ {ex}", user_msg

    for batch_start in range(0, len(items), BATCH_SIZE):
        batch = items[batch_start: batch_start + BATCH_SIZE]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(call_api, s): s for s in batch}
            for fut in concurrent.futures.as_completed(futures):
                sample, rationale, _ = fut.result()
                sid = str(sample["sample_id"])
                ok, reason = validate_rationale(rationale)
                think = build_think(sample, rationale) if ok else None
                results[sid] = {
                    "query":          sample["query"],
                    "answer_start":   sample["answer_start"],
                    "answer_end":     sample["answer_end"],
                    "mode":           sample.get("mode", "single"),
                    "difficulty":     sample.get("difficulty", {}).get("level"),
                    "confusability":  sample.get("difficulty", {}).get("confusability"),
                    "rationale":      rationale,
                    "think":          think,
                    "valid":          ok,
                    "validation":     reason,
                }
                if args.test > 0:
                    print(f"[{sid}] level={sample.get('difficulty',{}).get('level')} | query: {sample['query']}")
                    print(f"  valid={ok} ({reason})")
                    if think:
                        print(f"  think:\n{think}")
                    else:
                        print(f"  rationale raw: {rationale}")
                    print()

        if not args.test:
            with open(args.output_file, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Saved {len(results)} (batch {batch_start // BATCH_SIZE + 1})", flush=True)

    if args.test:
        valid_count = sum(1 for r in results.values() if r.get("valid"))
        print(f"\n=== {len(results)} samples generated ===")
        print(f"Rationale-valid: {valid_count}/{len(results)}")
    else:
        with open(args.output_file, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nDone → {args.output_file}")


if __name__ == "__main__":
    main()
