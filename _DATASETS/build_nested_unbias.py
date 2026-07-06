"""Nested stratified sampling for v_unbias TAR.

- task ratio: ordering 25 / position 25 / duration 20 / count-instance 15 / count-distinct 15
- count answer (1~6) balanced (interleaved so nested prefixes stay balanced)
- count drawn from the answer-balanced count_pool first, topped up from TAR pool
- nested: 5k ⊂ 10k ⊂ 15k ⊂ 30k ⊂ 50k  (smaller = prefix of larger, same ratio)
- joins metadata to expose crop_mode / multi / first-event position for reporting
"""
import json, collections, random, os
random.seed(42)

TAR  = "_DATASETS/v_unbias_TAR_100k"
CPOOL= "_DATASETS/v_unbias_count_pool"
OUT  = "_DATASETS/v_unbias_nested"
RATIO = {'ordering':0.25, 'position':0.25, 'duration':0.20,
         'counting_instance':0.15, 'counting_distinct':0.15}
SIZES = [5000, 10000, 15000, 30000, 50000]

def load(base):
    d = json.load(open(f'{base}/sft_rephrased.json'))   # rephrased timeline captions
    d = d['annotation'] if isinstance(d, dict) else d
    m = json.load(open(f'{base}/metadata/train_metadata.json'))
    m = m['annotation'] if isinstance(m, dict) else m
    meta = {x['sample_id']: x for x in m}
    for x in d:
        mm = meta.get(x.get('recipe_id'), {})
        el = mm.get('event_layout') or []
        x['_crop'] = mm.get('crop_mode', '?')
        x['_distinct'] = len(set(e.get('audiocap_id') for e in el))
        x['_multi'] = 'multi' if x['_distinct'] > 1 else 'single'
        td = mm.get('total_duration', 0) or 1
        x['_pos'] = min((e['start'] for e in el), default=0) / td
    return d

print("[load] TAR + count_pool ...")
tar   = load(TAR)
cpool = load(CPOOL)

# task pools — count from balanced cpool first, then TAR count as backup
by_task = collections.defaultdict(list)
for x in tar:
    if x['subtask'] in ('ordering', 'position', 'duration'):
        by_task[x['subtask']].append(x)
for x in cpool:
    if x['subtask'] in ('counting_instance', 'counting_distinct'):
        by_task[x['subtask']].append(x)
for x in tar:  # backup count
    if x['subtask'] in ('counting_instance', 'counting_distinct'):
        by_task[x['subtask']].append(x)

for t in RATIO:
    print(f"  pool {t}: {len(by_task[t])}")

def interleave_balanced(pool, key):
    """Round-robin across answer buckets so any prefix is answer-balanced."""
    buckets = collections.defaultdict(list)
    for x in pool:
        random.shuffle  # noop placeholder
    for x in pool:
        buckets[str(x[key])].append(x)
    for b in buckets.values():
        random.shuffle(b)
    order = sorted(buckets, key=lambda b: -len(buckets[b]))
    out, i = [], 0
    while any(buckets[b] for b in order):
        b = order[i % len(order)]
        if buckets[b]:
            out.append(buckets[b].pop())
        i += 1
    return out

# build the 50k selection per task (largest), then nested prefixes
sel_by_task = {}
for t, r in RATIO.items():
    need = int(SIZES[-1] * r)
    pool = by_task[t]
    if 'counting' in t:
        ordered = interleave_balanced(pool, 'correct')   # answer-balanced order
    else:
        ordered = pool[:]; random.shuffle(ordered)
    if len(ordered) < need:
        print(f"  ⚠️ {t}: pool {len(ordered)} < need {need} — short by {need-len(ordered)}")
    sel_by_task[t] = ordered[:need]

os.makedirs(OUT, exist_ok=True)
for size in SIZES:
    out = []
    for t, r in RATIO.items():
        k = int(size * r)
        out.extend(sel_by_task[t][:k])   # nested prefix
    # strip helper fields
    clean = [{k: v for k, v in x.items() if not k.startswith('_')} for x in out]
    json.dump({'annotation': clean}, open(f'{OUT}/tar_{size//1000}k.json', 'w'),
              ensure_ascii=False)
    # report
    tc = collections.Counter(x['subtask'] for x in out)
    cinst = collections.Counter(str(x['correct']) for x in out if x['subtask']=='counting_instance')
    print(f"[{size//1000}k] tasks={dict(tc)}  count-inst answer={dict(sorted(cinst.items()))}")
print("done →", OUT)
