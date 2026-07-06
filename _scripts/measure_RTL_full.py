"""Measure full R_TL = (1/max(N,M)) sum tIoU x Jaccard(label) on TEC-val.

The eval_reasoning_val.py timeline_H uses boundary tIoU ONLY (S_temp).
Paper R_TL = S_temp x S_event (Jaccard lexical). This recomputes the full version.
"""
import json, re, sys
sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO')
from grpo_audio import _hungarian_mean_tiou_lex
import numpy as np

GT_SRC = '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1/sft_mcq_v2_val_think.json'

def parse_segs_labeled(text):
    m = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    body = m.group(1) if m else text
    pat = r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*(.*?)(?=\s*\d+\.?\d*\s*(?:to|-)\s*\d+\.?\d*\s*s?\s*:|$)'
    out = []
    for mm in re.finditer(pat, body, re.DOTALL):
        s, e = float(mm.group(1)), float(mm.group(2))
        lbl = mm.group(3).strip().rstrip('.').strip()
        if e > s:
            out.append((s, e, lbl))
    return out

def measure(results_path, label):
    # GT timeline lookup
    gt = json.load(open(GT_SRC))
    gt = gt.get('annotation', gt)
    gt_map = {}
    for s in gt:
        rid = s.get('recipe_id')
        gt_map[rid] = (parse_segs_labeled(s.get('text','')),
                       float(s.get('total_duration', s.get('duration', 0))))

    res = json.load(open(results_path))
    if isinstance(res, dict): res = res.get('annotation', res)

    rtls = []
    for r in res:
        rid = r.get('recipe_id')
        if rid not in gt_map: continue
        gt_segs, dur = gt_map[rid]
        if not gt_segs or dur <= 0: continue
        pred_segs = parse_segs_labeled(r.get('response',''))
        rtl = _hungarian_mean_tiou_lex(pred_segs, gt_segs, dur)
        rtls.append(rtl)
    print(f"{label:<28} R_TL(full,tIoUxJaccard) = {np.mean(rtls):.4f}  (n={len(rtls)})")
    return np.mean(rtls)

if __name__ == '__main__':
    base = '/home1/irteam/Qwen2Audio-GRPO/Eval'
    print("=== Full R_TL (Hungarian tIoU x Jaccard lexical) on TEC-val ===\n")
    g = measure(f'{base}/sft_paper_final_rat_v4/reasoning_val.json/all_results.json', 'V4 GRA (SFT)')
    t = measure(f'{base}/grpo_paper_final_rat_v4_jaccard/reasoning_val.json/all_results.json', 'V4 +TCRR (jaccard)')
    print(f"\nΔTCRR (full R_TL): {g:.4f} -> {t:.4f} ({t-g:+.4f})")
    # v3 for reference
    print()
    g3 = measure(f'{base}/sft_paper_final_rat_v3/reasoning_val.json/all_results.json', 'v3 GRA (ref)')
    t3 = measure(f'{base}/grpo_paper_final_rat_v3_jaccard/reasoning_val.json/all_results.json', 'v3 +TCRR (ref)')
    print(f"ΔTCRR v3 (full R_TL): {g3:.4f} -> {t3:.4f} ({t3-g3:+.4f})")
