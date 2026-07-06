#!/usr/bin/env python3
"""Pre-compute librosa segments for all queue items → segments_cache.json"""
import json, os, librosa
from tqdm import tqdm

QUEUE_FILE   = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/queue.json"
CACHE_FILE   = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/segments_cache.json"

TOP_DB     = 25
MARGIN     = 0.15
MERGE_GAP  = 1.0
MIN_DUR    = 0.3


def detect(audio_path, audio_len):
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        intervals = librosa.effects.split(y, top_db=TOP_DB, frame_length=512, hop_length=128)
        if len(intervals) == 0:
            return [{"start": 0.0, "end": round(float(audio_len), 2)}]

        segs = []
        for s, e in intervals:
            start = max(0.0, float(s / sr) - MARGIN)
            end   = min(float(audio_len), float(e / sr) + MARGIN)
            if end - start >= MIN_DUR:
                segs.append([round(start, 2), round(end, 2)])

        if not segs:
            return [{"start": 0.0, "end": round(float(audio_len), 2)}]

        merged = [segs[0]]
        for s, e in segs[1:]:
            if s - merged[-1][1] < MERGE_GAP:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        return [{"start": s, "end": e} for s, e in merged]
    except Exception as ex:
        print(f"  ERR {audio_path}: {ex}")
        return [{"start": 0.0, "end": round(float(audio_len), 2)}]


def main():
    with open(QUEUE_FILE) as f:
        queue = json.load(f)

    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            cache = json.load(f)
        print(f"Resuming — already cached: {len(cache)}")

    todo = [item for item in queue if str(item["audiocap_id"]) not in cache]
    print(f"To process: {len(todo)}")

    for i, item in enumerate(tqdm(todo)):
        aid = str(item["audiocap_id"])
        cache[aid] = detect(item["audio_path"], item["audio_len"])
        if (i + 1) % 1000 == 0:
            with open(CACHE_FILE, "w") as f:
                json.dump(cache, f)

    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)

    n_single = sum(1 for v in cache.values() if len(v) == 1)
    n_multi  = sum(1 for v in cache.values() if len(v) > 1)
    print(f"\nDone! total={len(cache)}, single={n_single}, multi={n_multi}")


if __name__ == "__main__":
    main()
