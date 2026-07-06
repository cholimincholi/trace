"""LLM-judge faithfulness on TREA think traces.

Uses Qwen2.5-72B via vLLM OpenAI-compatible API to evaluate whether the
model's <think> reasoning identifies the ground-truth answer, accounting
for synonyms and paraphrases.

Output: JSON with per-sample judgment + summary statistics.

Usage:
    python eval_llm_judge_faithfulness.py \
        --trea_results /path/to/all_results.json \
        --output /path/to/judge_result.json \
        --concurrency 16
"""
import argparse, json, re, os, time, asyncio, sys
from openai import AsyncOpenAI
from tqdm import tqdm

JUDGE_PROMPT = """You are evaluating whether a model's reasoning identifies \
the ground-truth answer to an audio temporal-reasoning question.

Question: {question}

Ground-truth answer: {gt_answer}

Model's reasoning (the content inside <think>...</think>):
{think_text}

Does the model's reasoning explicitly identify or describe the ground-truth \
answer, possibly using synonyms, paraphrases, or descriptive phrases?

Consider:
- Direct mention (e.g., "airplane" matches "aircraft" or "plane")
- Descriptive identification (e.g., "rooster sound" matches "a bird crowing")
- Conceptual match (e.g., reasoning about the right event even if not named \
verbatim)

Answer with ONLY one word, no other text: YES or NO."""


def extract_think(response):
    if not response:
        return ""
    m = re.search(r"<think>(.*?)</think>", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fallback: unclosed think
    m = re.search(r"<think>(.*)", response, re.DOTALL)
    return m.group(1).strip() if m else ""


async def judge_one(client, model_name, sample, sem):
    """Judge a single sample. Returns dict with judgment."""
    async with sem:
        choices = sample.get("choices", [])
        gt_idx = sample.get("gt_idx", sample.get("correct_idx", -1))
        gt_text = sample.get("correct_text") or (
            choices[gt_idx] if 0 <= gt_idx < len(choices) else ""
        )
        question = sample.get("question") or sample.get("Q", "")
        response = sample.get("response", "") or sample.get("raw_output", "")
        think_text = extract_think(response)

        result = {
            "id": sample.get("id"),
            "subtask": sample.get("subtask"),
            "correct": bool(sample.get("correct", False)),
            "gt_text": gt_text,
            "think_present": bool(think_text),
        }

        if not think_text or not gt_text:
            result["judge_faithful"] = None
            result["raw_judge"] = "no_think_or_gt"
            return result

        prompt = JUDGE_PROMPT.format(
            question=question, gt_answer=gt_text, think_text=think_text[:2500]
        )
        try:
            resp = await client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=8,
                timeout=60,
            )
            raw = resp.choices[0].message.content.strip().upper()
            result["raw_judge"] = raw
            if "YES" in raw[:5]:
                result["judge_faithful"] = True
            elif "NO" in raw[:5]:
                result["judge_faithful"] = False
            else:
                result["judge_faithful"] = None
        except Exception as e:
            result["raw_judge"] = f"ERROR: {e}"
            result["judge_faithful"] = None
        return result


async def main_async(args):
    samples = json.load(open(args.trea_results))
    print(f"Loaded {len(samples)} samples from {args.trea_results}", flush=True)
    if args.limit > 0:
        samples = samples[: args.limit]
        print(f"Limited to {len(samples)}", flush=True)

    client = AsyncOpenAI(
        base_url=args.base_url, api_key="EMPTY", timeout=120.0
    )
    sem = asyncio.Semaphore(args.concurrency)

    tasks = [judge_one(client, args.model, s, sem) for s in samples]
    results = []
    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Judging"):
        results.append(await fut)

    # Summary stats
    by_cat = {"correct_faithful": 0, "shortcut": 0, "wrong_faithful": 0,
              "unfaithful_wrong": 0, "no_think": 0, "judge_failed": 0}
    n_total = len(results)
    for r in results:
        jf = r["judge_faithful"]
        c = r["correct"]
        if not r["think_present"]:
            by_cat["no_think"] += 1
            continue
        if jf is None:
            by_cat["judge_failed"] += 1
            continue
        if c and jf: by_cat["correct_faithful"] += 1
        elif c and not jf: by_cat["shortcut"] += 1
        elif not c and jf: by_cat["wrong_faithful"] += 1
        else: by_cat["unfaithful_wrong"] += 1

    n_judged = n_total - by_cat["no_think"] - by_cat["judge_failed"]
    summary = {
        "n_total": n_total,
        "n_judged": n_judged,
        "no_think": by_cat["no_think"],
        "judge_failed": by_cat["judge_failed"],
        "acc": sum(1 for r in results if r["correct"]) / n_total,
        "faith_rate": (by_cat["correct_faithful"] + by_cat["wrong_faithful"]) / max(n_judged, 1),
        "shortcut_rate": by_cat["shortcut"] / n_total,
        "categories": by_cat,
    }
    # Subtask breakdown
    subs = {}
    for r in results:
        s = r.get("subtask", "?")
        if s not in subs: subs[s] = {"n": 0, "correct": 0, "faith": 0, "short": 0}
        subs[s]["n"] += 1
        if r["correct"]: subs[s]["correct"] += 1
        jf = r["judge_faithful"]
        if jf is True: subs[s]["faith"] += 1
        if r["correct"] and jf is False: subs[s]["short"] += 1
    summary["by_subtask"] = subs

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump({"summary": summary, "results": results}, open(args.output, "w"), indent=2)
    print(f"\n=== Summary ===")
    print(f"  N total       : {n_total}")
    print(f"  Acc           : {summary['acc']*100:.2f}%")
    print(f"  Faith rate    : {summary['faith_rate']*100:.2f}%")
    print(f"  Shortcut rate : {summary['shortcut_rate']*100:.2f}%")
    print(f"  No think      : {by_cat['no_think']}")
    print(f"  Judge failed  : {by_cat['judge_failed']}")
    print(f"Saved → {args.output}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trea_results", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--base_url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen2.5-72B-Instruct")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="0 = all samples")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
