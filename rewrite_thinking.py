import json
import os
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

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
  (e.g. "A dog barking loudly" → "some loud barking" or "a dog going off")
- You MUST reference at least one sound NOT in the question to show awareness of full audio context
- Always use "to" for ranges: [11.7 to 14.9s], never use ~
- Output ONLY <think>...</think>, nothing else
- Vary sentence structure and length — no two samples should feel identical
- Avoid filler phrases: "Let's break this down", "Let's look at", "It's clear that", "Clearly", "It's interesting how"
- Don't repeat the conclusion twice

--- EXAMPLES ---

[comparative]
Q: Which sound lasts longer, 'A car horn beeps' or 'A man speaks over engine'?
Full audio: birds [0.0 to 5.0s], horn [11.7 to 14.9s], voice+engine [17.2 to 19.7s], rain [22.0 to 28.0s]

<think>
This audio has quite a mix — birds at the start, then a horn honking around [11.7 to 14.9s], someone talking over engine noise at [17.2 to 19.7s], and rain toward the end.

The honking runs about 3.2 seconds while the voice-over-engine part is around 2.5 seconds. So the horn segment is the longer one.
</think>

[before_after]
Q: What comes right after 'A door unlocks and opens'?
Full audio: woman talking [0.0 to 15.0s], footsteps [16.2 to 18.0s], door [27.5 to 29.8s], crowd noise [31.2 to 35.0s]

<think>
There's a woman speaking for most of the first half, some footsteps briefly at [16.2 to 18.0s], then a distinct click and creak of a door at [27.5 to 29.8s].

Right after that door sound, crowd noise comes in at [31.2 to 35.0s] — that's the answer.
</think>

[ordering]
Q: When does 'Birds chirping near water' appear for the second time?
Full audio: birds+water [3.1 to 7.2s], traffic [9.0 to 14.5s], birds+water [18.3 to 23.0s], wind [25.0 to 30.0s]

<think>
The nature sound — birds near water — shows up twice. First around [3.1 to 7.2s], then after some traffic noise in the middle, it comes back at [18.3 to 23.0s]. That second appearance is what the question is after.
</think>

[repetition]
Q: Which sound is repeated the most? Find its first occurrence.
Full audio: engine [0.0 to 5.0s], clapping [6.2 to 9.0s], engine [11.0 to 16.0s], speech [18.0 to 22.0s], engine [24.5 to 29.0s]

<think>
Going through the audio: an engine rumbling at the start [0.0 to 5.0s], then applause at [6.2 to 9.0s], the engine again at [11.0 to 16.0s], someone speaking at [18.0 to 22.0s], and the engine once more at [24.5 to 29.0s].

Everything else only shows up once. The engine sound repeats three times — first at [0.0 to 5.0s].
</think>"""


def format_segments(segments: list) -> str:
    lines = []
    for seg in segments:
        lines.append(
            f'  - "{seg["caption"]}" [{seg["concat_start"]:.1f} to {seg["concat_end"]:.1f}s]'
        )
    return "\n".join(lines)


def rewrite_sample(sample: dict, metadata: dict) -> dict:
    q = sample["Q"]
    original_text = sample["text"]

    think_start = original_text.find("<think>")
    think_end = original_text.find("</think>")
    answer_start = original_text.find("<answer>")

    if think_start == -1 or think_end == -1 or answer_start == -1:
        return sample

    original_think = original_text[think_start:think_end + len("</think>")]
    answer_part = original_text[answer_start:]

    reasoning_type = sample.get("reasoning_type", "")

    path = sample.get("path", "")
    concat_id = os.path.basename(path).replace(".wav", "")

    segment_info = ""
    if concat_id in metadata:
        segments = metadata[concat_id]["segments"]
        segment_info = f"\nFull audio segments:\n{format_segments(segments)}"

    user_msg = f"""Reasoning type: {reasoning_type}
Question: {q}{segment_info}
Original thinking (for reference only — rewrite this completely): {original_think}"""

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
            return sample

        new_sample = sample.copy()
        new_sample["text"] = new_think + "\n" + answer_part
        new_sample["original_think"] = original_think
        return new_sample

    except Exception as e:
        print(f"Error on {sample['recipe_id']}: {e}")
        return sample


def validate_timestamps(original_text, rewritten_text):
    import re
    orig_answer = re.search(r"<answer>(.*?)</answer>", original_text)
    new_answer = re.search(r"<answer>(.*?)</answer>", rewritten_text)
    if orig_answer and new_answer:
        return orig_answer.group(1).strip() == new_answer.group(1).strip()
    return False


def process_batch(samples, metadata, max_workers=10):
    """병렬 처리로 속도 향상"""
    results = [None] * len(samples)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(rewrite_sample, sample, metadata): i
            for i, sample in enumerate(samples)
        }

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                print(f"Batch error at idx {idx}: {e}")
                results[idx] = samples[idx]

    return results


def main():
    input_path = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/temporal_reasoning_50k.json"
    metadata_path = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/metadata/train_metadata.json"
    output_path = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/temporal_reasoning_rewritten_test20.json"

    with open(input_path) as f:
        data = json.load(f)

    with open(metadata_path) as f:
        metadata = json.load(f)

    print(f"Loaded {len(metadata)} metadata entries")

    samples = data["annotation"]
    print(f"Total samples: {len(samples)}")

    random.seed(42)
    # 20개만 gpt-4o로 테스트
    test_samples = random.sample(samples, min(20, len(samples)))

    # 병렬 처리
    print("Processing with ThreadPoolExecutor (gpt-4o, 20 samples)...")

    # gpt-4o로 변경해서 테스트
    global client
    results = process_batch(test_samples, metadata, max_workers=10)

    rewritten = []
    failed = 0
    ts_mismatch = 0

    for original, result in zip(test_samples, results):
        if result is None:
            rewritten.append(original)
            failed += 1
        elif not validate_timestamps(original["text"], result["text"]):
            ts_mismatch += 1
            rewritten.append(original)  # revert
        else:
            rewritten.append(result)
            if result is original:
                failed += 1

    output = {"annotation": rewritten}
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Saved {len(rewritten)} samples")
    print(f"Failed/unchanged: {failed}")
    print(f"Timestamp mismatch (reverted): {ts_mismatch}")

    # 타입별 예시 출력
    print("\n=== Examples by type ===")
    shown_types = set()
    for s in rewritten:
        t = s.get("reasoning_type", "")
        if t not in shown_types and "original_think" in s:
            shown_types.add(t)
            print(f"\n--- {t} ---")
            print(f"Q: {s['Q']}")
            print(f"BEFORE: {s.get('original_think', '')}")
            print(f"AFTER:  {s['text']}")
            print("-" * 60)
        if len(shown_types) >= 5:
            break


if __name__ == "__main__":
    main()
