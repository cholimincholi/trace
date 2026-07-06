#!/usr/bin/env python3
"""
Auto-annotate AudioCaps clips using energy-based segmentation.
- Single segment → auto-save
- Multi segment → add to manual review queue
"""
import json
import os
import numpy as np
import librosa
from tqdm import tqdm

QUEUE_FILE = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/queue.json"
ANNOTATION_FILE = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/annotations.json"
REVIEW_FILE = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/review_queue.json"

# Params
TOP_DB = 25          # silence threshold (dB below peak)
MARGIN = 0.15        # padding around each region (seconds)
MERGE_GAP = 1.0      # merge if gap between regions < this (seconds)
MIN_DUR = 0.3        # minimum region duration after merge


def detect_segments(audio_path, audio_len):
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        intervals = librosa.effects.split(y, top_db=TOP_DB, frame_length=512, hop_length=128)
        if len(intervals) == 0:
            return [{"start": 0.0, "end": round(audio_len, 2)}]

        # Add margin
        segs = []
        for s, e in intervals:
            start = max(0.0, s / sr - MARGIN)
            end = min(audio_len, e / sr + MARGIN)
            if end - start >= MIN_DUR:
                segs.append([round(start, 2), round(end, 2)])

        if not segs:
            return [{"start": 0.0, "end": round(audio_len, 2)}]

        # Merge if gap < MERGE_GAP
        merged = [segs[0]]
        for s, e in segs[1:]:
            if s - merged[-1][1] < MERGE_GAP:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        return [{"start": float(s), "end": float(e)} for s, e in merged]

    except Exception as ex:
        print(f"  ERROR {audio_path}: {ex}")
        return [{"start": 0.0, "end": round(audio_len, 2)}]


def main():
    with open(QUEUE_FILE) as f:
        queue = json.load(f)

    # Load existing annotations
    if os.path.exists(ANNOTATION_FILE):
        with open(ANNOTATION_FILE) as f:
            annotations = json.load(f)
    else:
        annotations = {}

    # Load existing review queue
    if os.path.exists(REVIEW_FILE):
        with open(REVIEW_FILE) as f:
            review_queue = json.load(f)
        reviewed_ids = {str(r["audiocap_id"]) for r in review_queue}
    else:
        review_queue = []
        reviewed_ids = set()

    # Filter unannotated
    todo = [item for item in queue
            if str(item["audiocap_id"]) not in annotations
            and str(item["audiocap_id"]) not in reviewed_ids]

    print(f"Total queue: {len(queue)}")
    print(f"Already annotated: {len(annotations)}")
    print(f"Already in review: {len(reviewed_ids)}")
    print(f"To process: {len(todo)}")

    auto_saved = 0
    added_to_review = 0

    for item in tqdm(todo, desc="Auto-annotating"):
        aid = str(item["audiocap_id"])
        audio_path = item["audio_path"]
        audio_len = item["audio_len"]

        segs = detect_segments(audio_path, audio_len)

        if len(segs) == 1:
            # Single segment → auto-save
            annotations[aid] = {
                "audiocap_id": item["audiocap_id"],
                "caption": item["caption"],
                "audio_path": audio_path,
                "segments": [{"start": segs[0]["start"], "end": segs[0]["end"], "query": item["caption"]}],
                "audio_len": audio_len,
                "status": "auto",
            }
            auto_saved += 1
        else:
            # Multi segment → manual review
            review_queue.append({
                "audiocap_id": item["audiocap_id"],
                "caption": item["caption"],
                "audio_path": audio_path,
                "audio_len": audio_len,
                "suggested_segments": segs,
            })
            added_to_review += 1

        # Save every 500
        if (auto_saved + added_to_review) % 500 == 0:
            with open(ANNOTATION_FILE, "w") as f:
                json.dump(annotations, f, indent=2, ensure_ascii=False)
            with open(REVIEW_FILE, "w") as f:
                json.dump(review_queue, f, indent=2, ensure_ascii=False)

    # Final save
    with open(ANNOTATION_FILE, "w") as f:
        json.dump(annotations, f, indent=2, ensure_ascii=False)
    with open(REVIEW_FILE, "w") as f:
        json.dump(review_queue, f, indent=2, ensure_ascii=False)

    print(f"\nDone!")
    print(f"  Auto-saved (single segment): {auto_saved}")
    print(f"  Added to review (multi segment): {added_to_review}")
    print(f"  Total annotations: {len(annotations)}")
    print(f"  Review queue: {REVIEW_FILE} ({len(review_queue)} items)")


if __name__ == "__main__":
    main()
