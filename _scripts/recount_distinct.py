#!/usr/bin/env python3
"""Recount distinct sound SOURCES from timeline captions via 72B, to decompose
the counting_distinct failure into (a) annotation undercount, (b) model
counting-step error, (c) model perception gap. No retraining."""
import json, re, asyncio, argparse
from openai import AsyncOpenAI

SYS = "You count distinct sound sources in an audio event timeline."
TMPL = """Here is an event timeline (each line: time span + caption):
{tl}

Count the number of DISTINCT sound sources/categories across ALL segments.
Rules:
- Count each distinct source once, even if it repeats across multiple segments.
- One caption may contain multiple distinct sources: "wind blowing and water splashing" = 2 (wind, water); "three men talking while a boat engine runs" = 2 (speech, engine).
- Do NOT count multiple actions of one source separately: "a car accelerates and skids" = 1 (car); "a frog croaks three times and a click occurs" = 2 (frog, click).
Respond with ONLY a single integer."""

def think(t):
    m = re.search(r"<think>(.*?)</think>", t or "", re.S)
    return (m.group(1).strip() if m else (t or "")).strip()

def to_int(s):
    m = re.search(r"-?\d+", str(s)); return int(m.group()) if m else None

async def count72b(client, sem, tl):
    if not tl.strip(): return None
    async with sem:
        for _ in range(3):
            try:
                r = await client.chat.completions.create(
                    model="Qwen2.5-72B-Instruct", temperature=0.0, max_tokens=8,
                    messages=[{"role":"system","content":SYS},
                              {"role":"user","content":TMPL.format(tl=tl)}])
                v = to_int(r.choices[0].message.content)
                if v is not None: return v
            except Exception:
                await asyncio.sleep(2)
    return None

async def main(a):
    client = AsyncOpenAI(base_url="http://localhost:8002/v1", api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(24)
    res = json.load(open(f"{a.eval_dir}/all_results.json"))
    val = json.load(open(a.val_src)); val = val.get("annotation", val)
    gt_tl = {x["recipe_id"]: think(x.get("text","")) for x in val if x.get("subtask")=="counting_distinct"}
    cd = [x for x in res if x.get("subtask")=="counting_distinct"]

    async def one(x):
        rid = x.get("recipe_id")
        gtt = await count72b(client, sem, gt_tl.get(rid,""))
        mtt = await count72b(client, sem, think(x.get("response","")))
        return dict(rid=rid, gt_old=to_int(x.get("gt_answer")), model_ans=to_int(x.get("pred_answer")),
                    gt_true=gtt, model_tl=mtt, correct=bool(x.get("answer_correct")))
    rows = await asyncio.gather(*[one(x) for x in cd])
    json.dump(rows, open(a.output,"w"), indent=2)

    def mean(xs): xs=[v for v in xs if v is not None]; return sum(xs)/len(xs) if xs else float("nan")
    g_old=[r["gt_old"] for r in rows]; g_true=[r["gt_true"] for r in rows]
    m_ans=[r["model_ans"] for r in rows]; m_tl=[r["model_tl"] for r in rows]
    print(f"n={len(rows)}")
    print(f"  gt_old (label)            mean={mean(g_old):.2f}")
    print(f"  gt_true (72B on gt TL)    mean={mean(g_true):.2f}   <- annotation: gt_true vs gt_old gap = {mean(g_true)-mean(g_old):+.2f}")
    print(f"  model_ans (emitted)       mean={mean(m_ans):.2f}")
    print(f"  model_tl (72B on model TL) mean={mean(m_tl):.2f}")
    print(f"  -- counting-step error  (model_tl - model_ans) = {mean(m_tl)-mean(m_ans):+.2f}  (model undercounts its OWN timeline)")
    print(f"  -- perception gap        (gt_true - model_tl)   = {mean(g_true)-mean(m_tl):+.2f}  (model TL misses sources)")
    # accuracy under recount: if we score model_tl (recounted) against gt_true
    import math
    exact_old = sum(1 for r in rows if r["model_ans"]==r["gt_old"])/len(rows)
    exact_tl_true = sum(1 for r in rows if r["model_tl"] is not None and r["gt_true"] is not None and r["model_tl"]==r["gt_true"])/len(rows)
    near_tl_true = sum(1 for r in rows if r["model_tl"] is not None and r["gt_true"] is not None and abs(r["model_tl"]-r["gt_true"])<=1)/len(rows)
    print(f"  exact-match acc  current(model_ans vs gt_old)        = {100*exact_old:.1f}%")
    print(f"  exact-match acc  recount(model_tl vs gt_true)        = {100*exact_tl_true:.1f}%")
    print(f"  within-1 acc     recount(model_tl vs gt_true)        = {100*near_tl_true:.1f}%")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="Eval/grpo_scale_tag20_tar20/tecval")
    ap.add_argument("--val_src", default="_DATASETS/Fair_TAR_Val/sft_mcq_v2_val_think.json")
    ap.add_argument("--output", default="Eval/recount_distinct_2020.json")
    asyncio.run(main(ap.parse_args()))
