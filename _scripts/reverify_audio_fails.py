"""Apply Claude's manual re-verification of LLM-flagged audio fails.

Re-verification rule (user-defined): fail count can only stay same or decrease.
Each reclassify entry must justify timeline contains GT (loose criteria miss).
"""
import json, os, sys

# SFT v3: audio fail samples that should be reasoning (timeline DOES contain GT)
SFT_V3_RECLASSIFY = {
    # recipe_id: reason
    'rsng_val_ordering_000045': 'GT "engine running and sputtering" — TL has "motorcycle engine idling and vibrating" (same engine class)',
    'rsng_val_nth_000058': 'GT "Engine vibrating and grinding" — TL has "helicopter engine running" ×3 (same engine class)',
    'rsng_val_duration_000138': 'GT "Race car motors" — TL has "large motor vehicle engine" (same motor class)',
    'rsng_val_nth_000143': 'GT "duck squawking + wind" — TL has "duck quacking" (multi-comp duck present)',
    'rsng_val_counting_000167': 'GT 2 — TL has 2 "large motor vehicle" segments, model said 1 (TL-internal count fail)',
    'rsng_val_nth_000299': 'GT "baby laughing + man speaks" — TL has "baby laughs" ×3 (multi-comp baby present)',
    'rsng_val_duration_000308': 'GT "engine chugging + hissing" — TL has "vehicle accelerates + engine revs down" (engine present)',
}

# v3+Jaccard: same logic
V3_JACCARD_RECLASSIFY = {
    'rsng_val_ordering_000034': 'GT "car speeding + tires squeal" — TL has "car engine revving and accelerating" (same car class)',
    'rsng_val_counting_000049': 'GT 4 — TL has "leaves rustling" ×4, model said 3 (TL-internal count fail)',
    'rsng_val_nth_000120': 'GT "scraping + tapping + man speaking" — TL has "man speaking" (multi-comp present)',
    'rsng_val_duration_000126': 'GT "two ducks quaking" — TL has "duck quacking" (duck present)',
    'rsng_val_nth_000142': 'GT "duck call + ducks quack + guns fire" — TL has "gun firing" (multi-comp gun present)',
    'rsng_val_nth_000143': 'GT "duck squawking + wind" — TL has "duck quacking" (multi-comp duck present)',
    'rsng_val_ordering_000231': 'GT "spraying + police siren" — TL has "loud machine is spraying" (spraying present)',
    'rsng_val_ordering_000238': 'GT "birds cooing/wings/birds chirping/adult male speaking" — TL has "person talking" (multi-comp speech present)',
    'rsng_val_nth_000299': 'GT "baby laughing + man speaks" — TL has "baby laughing" ×2 (baby present)',
    'rsng_val_ordering_000389': 'GT "two swishes + swoosh" — TL has "whoosh followed by loud explosion" (whoosh = swoosh)',
    'rsng_val_ordering_000402': 'GT "person whistling + guitar playing music" — TL has "music + guitar playing" (guitar present)',
    'rsng_val_ordering_000488': 'GT "two quacks + wings flapping" — TL has "pigeons cooing and wings flapping" (multi-comp wings present)',
    'rsng_val_duration_000496': 'GT "humming + thunder + wind" — TL has "wind blowing" + "vehicle engine running" (multi-comp wind+humming present)',
}


def apply(path_in, reclassify, path_out):
    data = json.load(open(path_in))
    from collections import defaultdict
    cat = defaultdict(lambda: defaultdict(int))
    for s in data['samples']:
        sub = s['subtask']
        cls = s['cls']
        if s['recipe_id'] in reclassify and cls == 'AUDIO':
            s['cls_original'] = 'AUDIO'
            s['cls'] = 'REASONING'
            s['reverify_reason'] = reclassify[s['recipe_id']]
            cls = 'REASONING'
        cat[sub]['total'] += 1
        cat[sub][cls.lower()] += 1

    # Summary
    print(f"\n=== {path_in.split('/')[-1]} after re-verification ===")
    print(f"{'subtask':<22} {'wrong':<7} {'AUDIO':<7} {'REASONING':<11} {'PARSER':<7}")
    tot = defaultdict(int)
    for sub, v in cat.items():
        print(f"{sub:<22} {v['total']:<7} {v.get('audio',0):<7} {v.get('reasoning',0):<11} {v.get('parser',0):<7}")
        for k in ['audio','reasoning','parser','llm_fail','total']:
            tot[k] += v.get(k, 0)
    print(f"TOTAL: AUDIO {tot['audio']}/{tot['total']} ({100*tot['audio']/tot['total']:.1f}%), "
          f"REASONING {tot['reasoning']}/{tot['total']} ({100*tot['reasoning']/tot['total']:.1f}%)")

    data['per_subtask_reverified'] = {k: dict(v) for k, v in cat.items()}
    data['reverify_reclassified'] = list(reclassify.keys())
    json.dump(data, open(path_out, 'w'), indent=2)
    print(f"Saved → {path_out}")
    return tot


if __name__ == '__main__':
    base = '/home1/irteam/Qwen2Audio-GRPO/Eval/_failure_analysis'
    t1 = apply(f'{base}/sft_v3_loose.json', SFT_V3_RECLASSIFY, f'{base}/sft_v3_loose_reverified.json')
    t2 = apply(f'{base}/v3_jaccard_loose.json', V3_JACCARD_RECLASSIFY, f'{base}/v3_jaccard_loose_reverified.json')

    print("\n=== Comparison (after re-verify) ===")
    print(f"{'model':<22} {'wrong':<7} {'AUDIO':<14} {'REASONING':<14}")
    print(f"{'SFT v3':<22} {t1['total']:<7} {t1['audio']:>3} ({100*t1['audio']/t1['total']:5.1f}%) "
          f"{t1['reasoning']:>3} ({100*t1['reasoning']/t1['total']:5.1f}%)")
    print(f"{'v3+Jaccard GRPO':<22} {t2['total']:<7} {t2['audio']:>3} ({100*t2['audio']/t2['total']:5.1f}%) "
          f"{t2['reasoning']:>3} ({100*t2['reasoning']/t2['total']:5.1f}%)")

    # ΔAudio, ΔReasoning
    print(f"\nΔ after GRPO:")
    print(f"  audio_fail: {t1['audio']} → {t2['audio']} (Δ={t2['audio']-t1['audio']:+d})")
    print(f"  reasoning_fail: {t1['reasoning']} → {t2['reasoning']} (Δ={t2['reasoning']-t1['reasoning']:+d})")
