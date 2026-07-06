import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
import re

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

SYSTEM_PROMPT = """Your job is to write a NEW <think> block that sounds like someone actually LISTENING to the audio and reasoning about it.

The thinking should feel organic — sometimes you notice the key sound first, sometimes you scan through everything. This is NOT a rigid template.

General flow (vary this naturally):
1. Mention what you hear overall — reference several sounds using the full segment info
2. Identify the relevant sounds with their timestamps as you "notice" them
3. Reason about the answer based on the question's condition

Critical rules:
- Keep all timestamps EXACTLY the same as the original (do not change any numbers)
- NEVER copy caption text from the question verbatim — rephrase naturally
- You MUST reference at least one sound NOT in the question to show awareness of full audio context
- Always use "to" for ranges: [11.7 to 14.9s], never use ~
- Output ONLY <think>...</think>, nothing else
- Vary sentence structure and length — no two samples should feel identical
- Avoid filler phrases: "Let's break this down", "Let's look at", "It's clear that", "Clearly", "It's interesting how"
- Don't repeat the conclusion twice"""


def format_segments(segments_info):
    lines = []
    for seg in segments_info:
        lines.append(f'  - "{seg["caption"]}" [{seg["start"]} to {seg["end"]}s]')
    return "\n".join(lines)


def generate_thinking(sample):
    q = sample["Q"]
    answer = sample["answer"]
    reasoning_type = sample.get("reasoning_type", "")
    segments_info = sample.get("segments_info", [])

    segment_text = format_segments(segments_info)

    user_msg = f"""Reasoning type: {reasoning_type}
Question: {q}
Answer: {answer}
Full audio segments:
{segment_text}

Write a <think> block for this sample."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.9,
            max_tokens=400,
        )
        new_think = response.choices[0].message.content.strip()

        if "<think>" not in new_think or "</think>" not in new_think:
            return None

        return new_think

    except Exception as e:
        print(f"Error on {sample['recipe_id']}: {e}")
        return None


def validate_answer(think_text, answer):
    """Check the think block doesn't contradict the answer."""
    return True  # answer is separate, just check think exists


def main():
    input_path = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/temporal_reasoning_v2_50k.json"
    output_path = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/temporal_reasoning_v2_final.json"
    checkpoint_path = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/temporal_reasoning_v2_checkpoint.json"

    with open(input_path) as f:
        data = json.load(f)

    samples = data["annotation"]
    print(f"Total samples: {len(samples)}")

    # Resume from checkpoint if exists
    completed = {}
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            checkpoint = json.load(f)
        for s in checkpoint["annotation"]:
            completed[s["recipe_id"]] = s
        print(f"Resuming from checkpoint: {len(completed)} already done")

    remaining = [s for s in samples if s["recipe_id"] not in completed]
    print(f"Remaining: {len(remaining)}")
    print("Processing with gpt-4o, max_workers=5...")

    results = list(completed.values())
    failed = 0
    batch_size = 500

    for batch_start in range(0, len(remaining), batch_size):
        batch = remaining[batch_start:batch_start + batch_size]

        with ThreadPoolExecutor(max_workers=5) as executor:
            future_to_sample = {
                executor.submit(generate_thinking, s): s for s in batch
            }
            for future in as_completed(future_to_sample):
                sample = future_to_sample[future]
                think = future.result()
                if think:
                    new_sample = sample.copy()
                    new_sample["text"] = think + "\n<answer>" + sample["answer"] + "</answer>"
                    results.append(new_sample)
                else:
                    failed += 1
                    # Keep original without think
                    fallback = sample.copy()
                    fallback["text"] = "<think></think>\n<answer>" + sample["answer"] + "</answer>"
                    results.append(fallback)

        # Save checkpoint every batch
        checkpoint_data = {"annotation": results}
        with open(checkpoint_path, "w") as f:
            json.dump(checkpoint_data, f, ensure_ascii=False)

        done = batch_start + len(batch)
        print(f"Progress: {done}/{len(remaining)} | failed so far: {failed}")

    # Final save
    output = {"annotation": results}
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Saved {len(results)} samples to {output_path}")
    print(f"Failed: {failed}")

    # 타입별 예시
    print("\n=== Sample Results ===")
    shown = set()
    for s in results:
        t = s.get("reasoning_type", "")
        if t not in shown and "text" in s and "<think></think>" not in s["text"]:
            shown.add(t)
            print(f"\n--- {t} ---")
            print(f"Q: {s['Q']}")
            print(f"A: {s['text'][:300]}")
            print("-" * 60)
        if len(shown) >= 5:
            break


if __name__ == "__main__":
    main()
