"""TREA timeline-audio (T) via decoded-vs-GT timeline (question-INDEPENDENT).
GT events = source category sequence (ESC-50), spans by equal division of audio duration.
A GT event is detected if a decoded segment overlaps it (>0.5) AND a 72B LLM judges the
decoded description to be the SAME sound event. T-grounding = detection rate;
T-inconsistency = 1 - grounding. R (timeline-answer) is measured separately (judge)."""
import json, re, asyncio, argparse, os, csv, ast, sys
from collections import defaultdict
import soundfile as sf
sys.path.insert(0, "/home1/irteam/Qwen2Audio-GRPO/_scripts")
from llm_judge_consistency import MATCH_RULE
from openai import AsyncOpenAI

BASE = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA/TREA_dataset"
THRESH = 0.5

def load_gt(sub):
    out = {}
    for r in csv.DictReader(open(f"{BASE}/{sub}/{sub}_with_metadata.csv")):
        i = str(r["id"])
        if r.get("source_categories"):
            cats = ast.literal_eval(r["source_categories"])
        else:  # duration: reverse cat_mapping over audiopath_list
            apl = ast.literal_eval(r["audiopath_list"]); cm = ast.literal_eval(r["cat_mapping"])
            rev = {p: c for c, p in cm.items()}
            cats = [rev.get(p, os.path.basename(p)) for p in apl]
        ap = f"{BASE}/{sub}/audios/{i}.wav"
        dur = sf.info(ap).duration if os.path.exists(ap) else len(cats) * 5.0
        out[i] = (cats, dur)
    return out
GT = {s: load_gt(s) for s in ["order", "count", "duration"]}

def parse_tl(resp):
    m = re.search(r"<think>(.*?)</think>", resp or "", re.S); b = m.group(1) if m else (resp or "")
    return [(float(a), float(b2), d.strip()) for a, b2, d in
            re.findall(r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)s?\s*:\s*([^\n.]+)", b)]
def ov(a0,a1,b0,b1): return max(0.0, min(a1,b1)-max(a0,b0))/max(b1-b0,1e-6)

PROMPT = """Do these two audio-event descriptions refer to the SAME real-world sound source/event?
{match_rule}
Description A (ground truth): {gt}
Description B (model): {pred}
Reply with exactly YES (same) or NO (different)."""
async def judge(client, model, gt, pred, sem):
    async with sem:
        try:
            r = await client.chat.completions.create(model=model,
                messages=[{"role":"user","content":PROMPT.format(match_rule=MATCH_RULE,gt=gt,pred=pred)}],
                temperature=0.0, max_tokens=4, timeout=60)
            raw = r.choices[0].message.content.strip().upper()
            if "YES" in raw[:4]: return True
            if "NO" in raw[:4]: return False
        except Exception: pass
        return None

async def main(a):
    data = json.load(open(a.results))   # consistency_v2 trea_*.json (has id, group, timeline)
    samples = []; pairset = set()
    for r in data:
        sub = r.get("group"); i = str(r.get("id"))
        if sub not in GT or i not in GT[sub]: continue
        cats, dur = GT[sub][i]; n = len(cats); span = dur / max(n,1)
        gts = [(k*span, (k+1)*span, cats[k]) for k in range(n)]
        ms = parse_tl(r.get("timeline") or r.get("response",""))
        ev = []
        for (g0,g1,gl) in gts:
            cand = [m2 for (m0,m1,m2) in ms if ov(m0,m1,g0,g1) > THRESH]
            ev.append((gl, cand))
            for d in cand: pairset.add((gl, d))
        samples.append(dict(id=i, group=sub, events=ev, E=bool(r.get("E"))))
    client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(a.concurrency)
    pairs = list(pairset)
    verd = await asyncio.gather(*[judge(client, a.model, gl, d, sem) for gl,d in pairs])
    jmap = {p:v for p,v in zip(pairs, verd)}
    by = defaultdict(lambda:[0,0]); tot=[0,0]; persample=[]
    for s in samples:
        det=n=0
        for (gl,cand) in s["events"]:
            hit = any(jmap.get((gl,d)) for d in cand)
            by[s["group"]][0]+=int(hit); by[s["group"]][1]+=1
            tot[0]+=int(hit); tot[1]+=1
            det+=int(hit); n+=1
        persample.append(dict(id=s["id"],group=s["group"],grounded=det,n_gt=n,
                              T_ok=(det/max(n,1))>=0.5, E=s["E"]))
    if a.dump: json.dump(persample, open(a.dump,"w"), indent=1)
    def inc(d,t): return (1-d/max(t,1))*100
    print(f"=== {a.label} TREA timeline-audio (decoded vs GT, question-independent) ===")
    print(f"  OVERALL  T-grounding {tot[0]/max(tot[1],1)*100:.1f}%  T-incon {inc(*tot):.1f}%  (GT events={tot[1]}, {len(pairs)} pairs)")
    for g in ["order","count","duration"]:
        d,t = by[g]; print(f"    {g:9s} T-incon {inc(d,t):5.1f}%  (grounding {d/max(t,1)*100:.1f}%, n={t})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--label", default="m")
    ap.add_argument("--base_url", default="http://localhost:8002/v1")
    ap.add_argument("--model", default="Qwen2.5-72B-Instruct"); ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--dump", default="")
    asyncio.run(main(ap.parse_args()))
