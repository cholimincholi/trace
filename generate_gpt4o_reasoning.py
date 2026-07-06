"""
Generate GPT-4o reasoning from hint descriptions.
Step 3: hint_description + question + choices (NO GT) → reasoning + answer

Usage:
    python generate_gpt4o_reasoning.py \
        --input _DATASETS/avqa_captioning/hintdesc_filtered.json \
        --output _DATASETS/avqa_captioning/gpt4o_reasoning_all.json \
        --workers 50
"""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from tqdm import tqdm


def build_prompt(d):
    choices_str = "\n".join(f"({chr(65+j)}) {c}" for j, c in enumerate(d["choices"]))
    return f"""You are an audio reasoning expert. Given an audio description and a multiple-choice question, provide rigorous reasoning to determine the correct answer.

Audio Description: {d['reasoning']}

Question: {d['question']}
{choices_str}

Instructions:
1. Identify ALL specific auditory cues from the description (pitch, rhythm, duration, intensity, pattern).
2. For EACH answer choice, explicitly state whether the audio evidence supports or contradicts it, and WHY.
3. If multiple choices seem plausible, explain the acoustic distinction that differentiates them.
4. Use causal reasoning: explain HOW the sound properties lead to your conclusion.
5. Conclude with your answer.

Output: 4-6 sentences of detailed reasoning (80-120 words). Every claim must cite a specific audio cue. Then state "Answer: (X)" on the last line."""


def process_one(client, d, max_retries=5):
    import time
    for attempt in range(max_retries):
        try:
            prompt = build_prompt(d)
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0.3,
            )
            out = resp.choices[0].message.content.strip()

            answer_match = re.search(r"Answer:\s*\(([A-D])\)", out)
            pred = answer_match.group(1) if answer_match else "?"
            gt_letter = d["gt_answer"].split("(")[1][0] if "(" in d["gt_answer"] else "?"

            # Split reasoning from answer line
            reasoning_only = re.sub(r"\n*Answer:.*$", "", out).strip()

            return {
                "id": d["id"],
                "question": d["question"],
                "choices": d["choices"],
                "gt_idx": d["gt_idx"],
                "gt_answer": d["gt_answer"],
                "audio_path": d["audio_path"],
                "hint_description": d["reasoning"],
                "gpt4o_reasoning": reasoning_only,
                "pred": f"({pred})",
                "correct": pred == gt_letter,
            }
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            return {
                "id": d["id"],
                "error": str(e),
                "correct": False,
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=50)
    parser.add_argument("--resume", type=str, default=None,
                        help="Previous output JSON to resume from (retry errors only)")
    parser.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY"))
    args = parser.parse_args()

    client = OpenAI(api_key=args.api_key)
    data = json.load(open(args.input))
    print(f"Loaded {len(data)} samples")

    # Resume: keep successful results, only retry errors
    prev_success = {}
    if args.resume and os.path.exists(args.resume):
        prev = json.load(open(args.resume))
        for r in prev:
            if "error" not in r:
                prev_success[r["id"]] = r
        data = [d for d in data if d["id"] not in prev_success]
        print(f"Resuming: {len(prev_success)} done, {len(data)} to retry")

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_one, client, d): d for d in data}
        for future in tqdm(as_completed(futures), total=len(data), desc="GPT-4o"):
            results.append(future.result())

    # Merge with previous successes
    if prev_success:
        results.extend(prev_success.values())

    # Sort by original order
    all_data = json.load(open(args.input))
    id_order = {d["id"]: i for i, d in enumerate(all_data)}
    results.sort(key=lambda x: id_order.get(x["id"], 0))

    correct = sum(1 for r in results if r.get("correct"))
    errors = sum(1 for r in results if "error" in r)
    print(f"Accuracy: {correct}/{len(results)} ({correct/len(results)*100:.1f}%)")
    print(f"Errors: {errors}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
