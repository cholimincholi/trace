import json
import random

with open('/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/temporal_reasoning_v2_50k.json') as f:
    data = json.load(f)['annotation']

by_type = {}
for d in data:
    t = d['reasoning_type']
    by_type.setdefault(t, []).append(d)

for t in ['ordering', 'before_after', 'comparative', 'counting', 'repetition']:
    sep = '=' * 60
    print(f"\n{sep}")
    print(f"  {t.upper()} (total: {len(by_type[t])})")
    print(sep)
    random.seed(123)
    samples = random.sample(by_type[t], min(3, len(by_type[t])))
    for i, s in enumerate(samples):
        print(f"\n  [{i+1}]")
        print(f"  Q: {s['Q']}")
        print(f"  A: {s['answer']}")
        segs = s['segments_info']
        ans_parts = s['answer'].split(' to ')
        print(f"  Segments ({len(segs)}):")
        for seg in segs:
            is_answer = (str(seg['start']) == ans_parts[0] and str(seg['end']) == ans_parts[1])
            marker = '  <-- ANSWER' if is_answer else ''
            print(f"    [{seg['start']} to {seg['end']}s] {seg['caption']}{marker}")
