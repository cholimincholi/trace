"""Raw Qwen2-Audio AMR eval on TEC val (sft_val_amr_1500.json).

Direct prompt asks the model for a start/end time range; we parse the response
and compute endpoint-aware tIoU vs ground truth.
"""
import argparse, json, os, re, sys
sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO')
import torch
from tqdm import tqdm
from eval_trea import chunk_audio, prepare_batch_inputs, load_audio, MODEL_PATH
from models.model import load_model


AMR_VAL = '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_Val/sft_val_amr_1500.json'


def parse_time_range(text):
    text = text.strip()
    pats = [
        r'(\d+\.?\d*)\s*(?:s|sec|seconds?)?\s*(?:-|to|–|—|until)\s*(\d+\.?\d*)\s*(?:s|sec|seconds?)?',
        r'from\s+(\d+\.?\d*)\s*(?:s|sec|seconds?)?\s+to\s+(\d+\.?\d*)\s*(?:s|sec|seconds?)?',
        r'between\s+(\d+\.?\d*)\s*(?:s|sec|seconds?)?\s+and\s+(\d+\.?\d*)\s*(?:s|sec|seconds?)?',
    ]
    for pat in pats:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                s, e = float(m.group(1)), float(m.group(2))
                if e > s and e < 1000: return (s, e)
            except: pass
    return None


def parse_gt(text):
    m = re.search(r'<answer>\s*(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*</answer>', text, re.IGNORECASE)
    if m: return (float(m.group(1)), float(m.group(2)))
    return None


def tiou_endpoint(pred, gt, dur):
    inter = max(0, min(pred[1], gt[1]) - max(pred[0], gt[0]))
    union = max(pred[1], gt[1]) - min(pred[0], gt[0])
    iou = inter/union if union > 0 else 0
    if iou == 0 or dur <= 0: return 0.0
    sp = max(0.0, 1.0 - abs(pred[0]-gt[0])/dur)
    ep = max(0.0, 1.0 - abs(pred[1]-gt[1])/dur)
    return iou * sp * ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--batch_size', type=int, default=8)
    args = ap.parse_args()

    data = json.load(open(AMR_VAL))
    ann = data.get('annotation', data)
    # filter is_negative=False (those have spans)
    ann = [s for s in ann if not s.get('is_negative', False)]
    ann = ann[:args.n]
    print(f'AMR val samples to eval: {len(ann)}')

    device = torch.device('cuda')
    config = {"model_path": MODEL_PATH, "lora": False, "lora_rank": 32,
              "lora_alpha": 64, "lora_dropout": 0.1,
              "freeze_audio_tower": True, "freeze_projector": False, "ckpt": None}
    print("Loading raw Qwen2-Audio...")
    model, processor = load_model(config); model = model.to(device).eval()

    gen_kwargs = dict(max_new_tokens=48, do_sample=False, num_beams=1)
    results = []
    n_batches = (len(ann) + args.batch_size - 1) // args.batch_size
    for bi in tqdm(range(n_batches)):
        batch = ann[bi*args.batch_size : (bi+1)*args.batch_size]
        bc, bp, bm = [], [], []
        for s in batch:
            try: wav = load_audio(s['path'])
            except: continue
            # use the Q field directly (already asks for time)
            q = s['Q']
            prompt = (f"{q} Output the start and end times in seconds only "
                      f"(e.g., 3.5 to 7.8).")
            bc.append(chunk_audio(wav)); bp.append(prompt); bm.append(s)
        if not bc: continue
        inputs = prepare_batch_inputs(processor, bc, bp, device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(input_ids=inputs["input_ids"],
                                 attention_mask=inputs["attention_mask"],
                                 input_features=inputs["input_features"],
                                 feature_attention_mask=inputs["feature_attention_mask"],
                                 n_chunks=inputs["n_chunks"], **gen_kwargs)
        new_ids = gen[:, inputs["input_ids"].shape[1]:]
        resps = processor.tokenizer.batch_decode(new_ids, skip_special_tokens=True)
        for s, resp in zip(bm, resps):
            pred = parse_time_range(resp)
            gt = parse_gt(s['text'])
            dur = float(s.get('total_duration', 0))
            t = tiou_endpoint(pred, gt, dur) if (pred and gt) else 0.0
            results.append({
                'recipe_id': s['recipe_id'],
                'query': s['Q'],
                'gt': list(gt) if gt else None,
                'pred': list(pred) if pred else None,
                'duration': dur,
                'response': resp[:120],
                'tIoU': t,
                'difficulty': s.get('difficulty', {}).get('measured_level','?'),
            })

    import numpy as np
    n = len(results)
    miou = float(np.mean([r['tIoU'] for r in results]))
    n_pred = sum(1 for r in results if r['pred'])
    n_zero = sum(1 for r in results if r['tIoU'] == 0)
    print(f'\nRaw AMR results (n={n}):')
    print(f'  mIoU: {miou:.4f}')
    print(f'  predictions parseable: {n_pred}/{n}')
    print(f'  tIoU=0 (total fail): {n_zero}/{n} ({100*n_zero/n:.1f}%)')
    # tIoU thresholds
    for thr in [0.3, 0.5, 0.7]:
        n_above = sum(1 for r in results if r['tIoU'] >= thr)
        print(f'  R@tIoU>={thr}: {n_above}/{n} ({100*n_above/n:.1f}%)')

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump({'summary': {'n': n, 'mIoU': miou, 'n_pred': n_pred, 'n_zero': n_zero},
              'results': results}, open(args.output, 'w'), indent=2, ensure_ascii=False)
    print(f'Saved → {args.output}')


if __name__ == '__main__':
    main()
