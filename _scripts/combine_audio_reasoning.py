"""Combine two failure criteria:
  AUDIO    = loose LLM-judge=NO (after Claude re-verification)
  REASONING = self-consistency check (model's own-timeline ↔ rationale step)

Each criterion is independent — a sample can fail both. Report:
  (1) Cross-tab (audio × reasoning)
  (2) Disjoint priority breakdown: PARSER > AUDIO_only > REASONING_only > BOTH > NEITHER
"""
import json
from collections import defaultdict


def load_samples(path, key='cls'):
    d = json.load(open(path))
    return {s['recipe_id']: s for s in d['samples']}


def combine(audio_path, sc_path, label):
    aud = load_samples(audio_path)
    sc = load_samples(sc_path)
    ids = set(aud) | set(sc)

    print(f"\n=== {label} (n={len(ids)} wrong) ===")
    # 2x2 cross-tab
    ct = defaultdict(int)
    by_sub = defaultdict(lambda: defaultdict(int))
    for rid in ids:
        a = aud.get(rid, {}).get('cls', '?')  # AUDIO / REASONING / PARSER
        s = sc.get(rid, {}).get('cls', '?')   # AUDIO / REASONING / PARSER
        sub = (aud.get(rid) or sc.get(rid)).get('subtask','?')
        # audio fail according to loose+verify: cls=='AUDIO'
        af = (a == 'AUDIO')
        # reasoning fail according to self-consistency: cls=='REASONING'
        rf = (s == 'REASONING')
        # parser priority
        if a == 'PARSER' or s == 'PARSER':
            cell = 'PARSER'
        elif af and rf:    cell = 'BOTH'
        elif af and not rf:cell = 'AUDIO_only'
        elif not af and rf:cell = 'REASONING_only'
        else:              cell = 'NEITHER'
        ct[cell] += 1
        by_sub[sub][cell] += 1

    n = sum(ct.values())
    print(f"{'Cell':<18} {'n':<5} {'%':<6}")
    for k in ['PARSER','AUDIO_only','REASONING_only','BOTH','NEITHER']:
        v = ct[k]; print(f"{k:<18} {v:<5} {100*v/n:5.1f}%")

    # Cross-tab compact
    audio_any = ct['AUDIO_only'] + ct['BOTH']
    reason_any = ct['REASONING_only'] + ct['BOTH']
    print(f"\nAudio-fail (any):     {audio_any}/{n} ({100*audio_any/n:.1f}%)")
    print(f"Reasoning-fail (any): {reason_any}/{n} ({100*reason_any/n:.1f}%)")

    # per-subtask disjoint
    print(f"\n{'subtask':<22} {'n':<5} {'A_only':<7} {'R_only':<7} {'BOTH':<6} {'NEITHER':<8} {'PARSER'}")
    for sub, v in by_sub.items():
        tot_sub = sum(v.values())
        print(f"{sub:<22} {tot_sub:<5} {v['AUDIO_only']:<7} {v['REASONING_only']:<7} {v['BOTH']:<6} {v['NEITHER']:<8} {v['PARSER']}")

    return ct, n


if __name__ == '__main__':
    base = '/home1/irteam/Qwen2Audio-GRPO/Eval/_failure_analysis'
    ct1, n1 = combine(f'{base}/sft_v3_loose_reverified.json', f'{base}/sft_v3_self_consistency.json', 'SFT v3')
    ct2, n2 = combine(f'{base}/v3_jaccard_loose_reverified.json', f'{base}/v3_jaccard_self_consistency.json', 'v3 + Jaccard GRPO')

    print(f"\n=== ΔGRPO ===")
    for k in ['PARSER','AUDIO_only','REASONING_only','BOTH','NEITHER']:
        d = ct2[k] - ct1[k]
        print(f"  {k:<18}: {ct1[k]:>3} → {ct2[k]:>3} (Δ={d:+d})")
    aud1 = ct1['AUDIO_only']+ct1['BOTH']; aud2 = ct2['AUDIO_only']+ct2['BOTH']
    rea1 = ct1['REASONING_only']+ct1['BOTH']; rea2 = ct2['REASONING_only']+ct2['BOTH']
    print(f"\nAudio-fail (any):     {aud1} → {aud2} (Δ={aud2-aud1:+d})")
    print(f"Reasoning-fail (any): {rea1} → {rea2} (Δ={rea2-rea1:+d})")
