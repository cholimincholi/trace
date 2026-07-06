#!/usr/bin/env python3
"""Pre-translate all queue captions to Korean."""
import json, time, os
from deep_translator import GoogleTranslator

QUEUE_FILE = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/queue.json"
OUTPUT = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/translations.json"

with open(QUEUE_FILE) as f:
    queue = json.load(f)

# Load existing cache
if os.path.exists(OUTPUT):
    with open(OUTPUT) as f:
        cache = json.load(f)
else:
    cache = {}

translator = GoogleTranslator(source='en', target='ko')
unique_captions = list({item["caption"] for item in queue} - set(cache.keys()))
print(f"Translating {len(unique_captions)} captions (already cached: {len(cache)})...")

for i, caption in enumerate(unique_captions):
    try:
        cache[caption] = translator.translate(caption)
    except Exception as e:
        print(f"  [{i}] ERROR: {e} — {caption}")
        cache[caption] = caption
    if (i + 1) % 100 == 0:
        with open(OUTPUT, "w") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        print(f"  {i+1}/{len(unique_captions)} saved")
        time.sleep(0.5)

with open(OUTPUT, "w") as f:
    json.dump(cache, f, ensure_ascii=False, indent=2)
print(f"Done! {len(cache)} translations saved to {OUTPUT}")
