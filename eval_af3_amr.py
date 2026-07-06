"""Audio Flamingo 3 zero-shot AMR (grounding) eval on CM / UnAV-100 / TUT-SE2017.

Loads AF3 once via the NVIDIA llava framework, prompts with the same grounding
instruction used for our other baselines, parses <answer>start to end</answer>,
and scores mIoU / R@0.3 / R@0.5 / R@0.7 (single-moment).

CASTELLA (multi-moment) is handled separately.
"""
import os, sys, json, re, argparse, time

AF3_MODEL = "/home1/irteam/baselines/audio-flamingo-3-hf"

GROUNDING_PROMPT = ("[Task: Audio Moment Retrieval]\n{Q}\n"
                    "Output the time span in <answer>start to end</answer> in seconds.")

BENCHES = {
    "cm":   "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Clotho-Moment/cm_test_eval.json",
    "unav": "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/UnAV-100/unav100_eval_amr.json",
    "tut":  "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/tutse2017/tut2017_eval.json",
}


def parse_amr(text):
    if text is None:
        return None
    m = re.search(r'<answer>\s*([\d.]+)\s*to\s*([\d.]+)\s*</answer>', text)
    if not m:  # AF3 native format: [start-end] caption
        m = re.search(r'\[\s*(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*\]', text)
    if not m:
        m = re.search(r'([\d.]+)\s*to\s*([\d.]+)', text)
    if not m:
        m = re.search(r'(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*seconds?', text)
    if m:
        try:
            return float(m.group(1)), float(m.group(2))
        except Exception:
            return None
    return None


def iou(pred, gt):
    if pred is None or gt is None:
        return 0.0
    ps, pe = pred; gs, ge = gt
    if pe < ps: ps, pe = pe, ps
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0.0


def load_records(path):
    raw = json.load(open(path))
    if isinstance(raw, dict):
        raw = list(raw.values())
    # unwrap single-element nesting: [[...]] or [ [...] ]
    while isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list):
        raw = raw[0]
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=list(BENCHES))
    ap.add_argument("--gpu", type=str, default="0")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--shard_total", type=int, default=1)
    ap.add_argument("--out_dir", default="/home1/irteam/Qwen2Audio-GRPO/Eval/af3_amr")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N samples")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.makedirs(args.out_dir, exist_ok=True)

    import torch
    from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

    print(f"[af3] loading model from {AF3_MODEL} ...", flush=True)
    processor = AutoProcessor.from_pretrained(AF3_MODEL)
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
        AF3_MODEL, device_map="auto", torch_dtype=torch.float32)
    model.eval()
    print("[af3] model loaded", flush=True)

    def af3_generate(audio_path, prompt_text):
        conversation = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "audio", "path": audio_path},
            ],
        }]
        inputs = processor.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True, return_dict=True,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        return processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    records = load_records(BENCHES[args.bench])
    if args.limit:
        records = records[:args.limit]
    records = records[args.shard_idx::args.shard_total]
    print(f"[af3] {args.bench}: {len(records)} samples (shard {args.shard_idx}/{args.shard_total})", flush=True)

    results = []
    t0 = time.time()
    for i, s in enumerate(records):
        path = s.get("path") or s.get("audio_path")
        Q = s.get("Q") or s.get("query")
        gt = parse_amr(s.get("text", ""))
        prompt = GROUNDING_PROMPT.format(Q=Q)
        try:
            resp = af3_generate(path, prompt)
            pred = parse_amr(resp)
            status = "ok"
        except Exception as e:
            resp, pred, status = f"ERR:{e}", None, "error"
        results.append({
            "qid": s.get("qid", s.get("recipe_id", i)),
            "Q": Q, "gt": gt, "pred": pred, "iou": iou(pred, gt),
            "raw": resp if isinstance(resp, str) else str(resp),
            "status": status,
        })
        if (i + 1) % 25 == 0:
            done = i + 1
            print(f"  [{args.bench} {args.shard_idx}] {done}/{len(records)} "
                  f"({(time.time()-t0)/done:.2f}s/it)", flush=True)

    ious = [r["iou"] for r in results if r["status"] == "ok"]
    n_ok = len(ious)
    metrics = {
        "bench": args.bench, "n": len(results), "n_ok": n_ok,
        "n_no_pred": sum(1 for r in results if r["status"] == "ok" and r["pred"] is None),
        "mIoU":  100 * float(sum(ious) / n_ok) if n_ok else 0.0,
        "R@0.3": 100 * float(sum(i >= 0.3 for i in ious) / n_ok) if n_ok else 0.0,
        "R@0.5": 100 * float(sum(i >= 0.5 for i in ious) / n_ok) if n_ok else 0.0,
        "R@0.7": 100 * float(sum(i >= 0.7 for i in ious) / n_ok) if n_ok else 0.0,
    }
    tag = f"{args.bench}_shard{args.shard_idx}of{args.shard_total}"
    json.dump(results, open(f"{args.out_dir}/{tag}_preds.json", "w"), ensure_ascii=False, indent=1)
    json.dump(metrics, open(f"{args.out_dir}/{tag}_metrics.json", "w"), indent=1)
    print("[af3] METRICS", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
