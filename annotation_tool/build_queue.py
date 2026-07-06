#!/usr/bin/env python3
"""
Clean single-event captions를 annotation queue로 만들기.
"""
import json
import re
import os
import random

ANNOTATION_FILE = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/train.json"
AUDIO_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/audios/train"
OUTPUT = "/home1/irteam/Qwen2Audio-GRPO/annotation_tool/queue.json"


def is_clean_single_event(caption):
    c = caption.lower()
    if re.search(r'\b(then|followed by|after|various|multiple|several)\b', c):
        return False
    if re.search(r'\b(sounds?|noises?)\b', c):
        return False
    if ' and ' in c:
        return False
    if len(caption.split()) < 3:
        return False
    return True


def main():
    with open(ANNOTATION_FILE) as f:
        data = json.load(f)

    # filter: clean single-event + audio file exists
    queue = []
    for item in data:
        if not is_clean_single_event(item["caption"]):
            continue
        audio_path = os.path.join(AUDIO_DIR, f"{item['audiocap_id']}.wav")
        if not os.path.exists(audio_path):
            continue
        queue.append({
            "audiocap_id": item["audiocap_id"],
            "caption": item["caption"],
            "audio_len": item["audio_len"],
            "audio_path": audio_path,
        })

    # shuffle for variety
    random.seed(42)
    random.shuffle(queue)

    with open(OUTPUT, "w") as f:
        json.dump(queue, f, indent=2, ensure_ascii=False)

    print(f"Queue built: {len(queue)} items → {OUTPUT}")


if __name__ == "__main__":
    main()
