"""TAG (grounding) → sft + nested 5k~50k.

Converts v_unbias_TAG_100k metadata (query + target_spans) into grounding sft
(Q = 'Find [the moment|ALL moments] when X occurs.' + '<answer>A to B, ...</answer>'),
then makes nested subsets 5k ⊂ 10k ⊂ 15k ⊂ 30k ⊂ 50k (random, grounding has no
task axis). Matches TAR nested sizes for joint pairing.
"""
import json, random, os
random.seed(42)

TAG = "_DATASETS/v_unbias_TAG_100k"
OUT = "_DATASETS/v_unbias_nested"
SIZES = [5000, 10000, 15000, 30000, 50000]

a = json.load(open(f'{TAG}/metadata/train_metadata.json'))
a = a['annotation'] if isinstance(a, dict) else a
ok = [x for x in a if x.get('success')]
random.shuffle(ok)
print(f"[tag] success pool: {len(ok)}")

def conv(x):
    q = x['query']
    spans = x['target_spans']
    Q = (f"Find ALL moments when '{q}' occurs." if len(spans) > 1
         else f"Find the moment when '{q}' occurs.")
    ans = ", ".join(f"{s:.3f} to {e:.3f}" for s, e in spans)
    return {
        'recipe_id': x['sample_id'], 'task': 'grounding', 'subtask': 'amr',
        'is_negative': False, 'path': x['audio_path'],
        'total_duration': x['total_duration'],
        'Q': Q, 'text': f"<answer>{ans}</answer>", 'mode': x.get('mode'),
    }

sel = ok[:SIZES[-1]]          # 50k pool (nested prefixes)
os.makedirs(OUT, exist_ok=True)
for size in SIZES:
    out = [conv(x) for x in sel[:size]]
    json.dump({'annotation': out}, open(f'{OUT}/tag_{size//1000}k.json', 'w'),
              ensure_ascii=False)
    nmulti = sum(1 for x in out if 'ALL' in x['Q'])
    print(f"[{size//1000}k] tag={len(out)}  (multi-span {nmulti}, single {len(out)-nmulti})")
print("done →", OUT)
