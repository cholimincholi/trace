#!/usr/bin/env python3
"""
Lexical-Surface Diversification — caption paraphrase pipeline.

Step 1/2 of the data diversification recipe:
    (1) extract every unique AudioCaps-style caption used as a timeline event
        label or MCQ option across the joint training set;
    (2) query Qwen2.5-72B-Instruct via vLLM with the prompt in
        paraphrase_prompt.py to produce three alternative phrasings per
        caption at the SAME lexical register (verbose natural sentence).

Output:
    {SHA1(caption): {"caption": str,
                     "rewrite_1": str, "rewrite_2": str, "rewrite_3": str,
                     "raw": str}}

Usage:
    # smoke test (200 captions)
    python paraphrase_qwen72b.py --test 200

    # full run on all unique captions
    python paraphrase_qwen72b.py --all

Requires:
    vLLM server with Qwen2.5-72B-Instruct serving OpenAI API at
        http://localhost:8010/v1
    Launch via _scripts/launch_qwen72b_vllm.sh
"""
import argparse, json, os, re, sys, time, hashlib, concurrent.futures
from pathlib import Path

from openai import OpenAI

from paraphrase_prompt import build_messages   # paper-worthy prompt

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_ID   = "Qwen2.5-72B-Instruct"
API_BASE   = "http://localhost:8002/v1"
BATCH_SIZE = 256
N_WORKERS  = 128

JOINT_FILE   = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/joint_paper_final_38k_rat_v4.json"
OUTPUT_FILE  = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/paraphrase_cache_v4.json"


# ── Caption extraction ─────────────────────────────────────────────────────
TIME_PAT = re.compile(r"\d+\.\d+\s*[-–]\s*\d+\.\d+\s*s?:\s*([^.<]+?)\.(?=\s|$|<)")

def extract_timeline_captions(text: str):
    """Return the per-segment caption strings from a <think> timeline block."""
    m = re.search(r"<think>(.*?)</think>", text or "", re.DOTALL)
    if not m:
        return []
    return [c.strip() for c in TIME_PAT.findall(m.group(1))]


def collect_unique_captions(joint_path: str):
    """Walk the joint training set and collect every distinct sound-event
    caption from timeline event labels in the TAR <think> blocks. We do NOT
    extract options or Q-quoted phrases for paraphrasing in the timeline-only
    design (options stay at original annotation)."""
    samples = json.load(open(joint_path))["annotation"]
    captions = set()
    n_tar, n_tl = 0, 0
    for s in samples:
        if s.get("task", "") == "grounding":
            continue
        n_tar += 1
        for cap in extract_timeline_captions(s.get("text", "")):
            captions.add(cap); n_tl += 1
    captions = {c for c in captions if 2 <= len(c.split()) <= 40 and c}
    print(f"[extract] TAR={n_tar}  timeline events={n_tl}  → "
          f"unique timeline captions={len(captions)}")
    return sorted(captions)


# ── Output parsing ─────────────────────────────────────────────────────────
def parse_paraphrases(raw: str):
    """Parse strict JSON {rewrite_1, rewrite_2, rewrite_3} from model output,
    tolerant to fences and stray whitespace."""
    if raw is None:
        return None
    s = raw.strip()
    s = re.sub(r"^```(?:json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b < 0:
        return None
    try:
        obj = json.loads(s[a : b + 1])
    except Exception:
        return None
    out = {}
    for k in ("rewrite_1", "rewrite_2", "rewrite_3"):
        v = obj.get(k)
        if not isinstance(v, str) or not v.strip():
            return None
        out[k] = v.strip()
    return out


# ── Main ───────────────────────────────────────────────────────────────────
def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def collect_clip_captions():
    """Original allowed-clip captions (tag ∪ tar) in the SAME short form used inside
    timelines (_fmt_short_cap), so this rephrase cache is reusable across ANY dataset
    build — no need to re-rephrase whenever we regenerate data."""
    CAPTYPE_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/caption_type"
    TRAIN = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/train.json"
    def captype(name):
        return set(x["audiocap_id"] for x in json.load(open(f"{CAPTYPE_DIR}/{name}.json")))
    seq, multi, single = captype("sequential"), captype("multi_listed"), captype("single_pure")
    def short(c):
        w = c.strip().rstrip('.').split()
        return ' '.join(w[:14])
    caps = set()
    for x in json.load(open(TRAIN)):
        aid = x["audiocap_id"]
        if (aid not in seq and aid not in multi) or (aid in single):   # tag ∪ tar
            caps.add(short(x["caption"]))
    caps = {c for c in caps if 2 <= len(c.split()) <= 40 and c}
    print(f"[clips] allowed clip captions (tag∪tar, short form) = {len(caps)}")
    return sorted(caps)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", type=int, help="Run on N captions (smoke test)")
    g.add_argument("--all",  action="store_true", help="Run on all unique captions")
    ap.add_argument("--output", default=OUTPUT_FILE)
    ap.add_argument("--joint",  default=JOINT_FILE)
    ap.add_argument("--source", choices=["joint", "clips"], default="joint",
                    help="clips = original allowed-clip captions (reusable cache); joint = timeline captions")
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="Higher temp encourages lexical diversity across rewrites.")
    ap.add_argument("--max_tokens",  type=int,   default=240)
    args = ap.parse_args()

    captions = collect_clip_captions() if args.source == "clips" else collect_unique_captions(args.joint)

    cache = {}
    if os.path.exists(args.output):
        cache = json.load(open(args.output))
        print(f"[resume] existing cache: {len(cache)} entries")

    todo = [c for c in captions if sha1(c) not in cache]
    if args.test:
        todo = todo[: args.test]
        print(f"[mode] TEST {args.test} captions")
    else:
        print(f"[mode] FULL run, {len(todo)} captions to paraphrase")

    if not todo:
        print("Nothing to do."); return

    client = OpenAI(api_key="EMPTY", base_url=API_BASE)

    def call(cap):
        try:
            resp = client.chat.completions.create(
                model=MODEL_ID,
                messages=build_messages(cap),
                temperature=args.temperature,
                top_p=0.9,
                max_tokens=args.max_tokens,
            )
            raw = resp.choices[0].message.content
        except Exception as e:
            return cap, None, f"ERR: {e!r}"
        parsed = parse_paraphrases(raw)
        return cap, parsed, raw

    t0 = time.time()
    n_ok, n_fail = 0, 0
    for bs in range(0, len(todo), BATCH_SIZE):
        batch = todo[bs : bs + BATCH_SIZE]
        with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            for cap, parsed, raw in ex.map(call, batch):
                key = sha1(cap)
                if parsed:
                    cache[key] = {"caption": cap, **parsed, "raw": raw}
                    n_ok += 1
                else:
                    cache[key] = {"caption": cap,
                                  "rewrite_1": None, "rewrite_2": None,
                                  "rewrite_3": None, "raw": raw,
                                  "parse_failed": True}
                    n_fail += 1
        with open(args.output, "w") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        dt = time.time() - t0
        done = bs + len(batch)
        rate = done / max(dt, 1e-6)
        eta = (len(todo) - done) / max(rate, 1e-6)
        print(f"  [batch] {done}/{len(todo)}  ok={n_ok}  fail={n_fail}  "
              f"rate={rate:.1f}/s  ETA={eta/60:.1f}min")

    print(f"\nDone. ok={n_ok} fail={n_fail}  cache={args.output}")
    if args.test:
        print("\n=== sample paraphrases ===")
        for cap in todo[:5]:
            e = cache[sha1(cap)]
            print(f"\nORIGINAL : {cap}")
            print(f"rewrite_1: {e.get('rewrite_1')}")
            print(f"rewrite_2: {e.get('rewrite_2')}")
            print(f"rewrite_3: {e.get('rewrite_3')}")


if __name__ == "__main__":
    main()
