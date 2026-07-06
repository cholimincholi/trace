"""Build single-moment counting samples for TEC v4.

Each sample:
  - Audio total length: 10s
  - Background: medium-difficulty ambient (target-related)
  - Foreground: 1 single clip, random crop (3-7s), random position in audio
  - Counting answer: 1 (foreground source only; background not counted)

Generates 400 counting_distinct=1 + 400 counting_instance=1 samples.

Usage:
  python build_single_moment_counting.py --n_distinct 400 --n_instance 400 --workers 16
"""
import argparse, json, os, random, sys, re
import multiprocessing as mp
from pathlib import Path
from math import ceil

import numpy as np
import scipy.io.wavfile as wavfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_audiocaps_concat import (
    load_and_resample, rms_normalize, crossfade_concat,
    get_valid_segments, crop_from_segment,
    init_worker, TARGET_SR, FG_DB, BG_DB, MIN_CROP_SEC,
    EMBS_DIR, SEG_CACHE, TRAIN_JSON, _resources,
)


# Config
AUDIO_DUR    = 10.0
FG_CROP_MIN  = 3.0
FG_CROP_MAX  = 7.0
BG_SIM_LO    = 0.30   # medium ambient (target-related)
BG_SIM_HI    = 0.60

# Question/rationale templates
COUNTING_INSTANCE_TEMPLATES = [
    "How many times does '{X}' occur in the audio?",
    "Count the number of '{X}' instances.",
    "How many '{X}' sounds are present?",
    "What is the count of '{X}' occurrences?",
    "How many times can '{X}' be heard?",
]
COUNTING_DISTINCT_TEMPLATES = [
    "How many distinct sound types are present in the audio?",
    "What is the number of unique sound classes?",
    "Count the distinct sound categories in the recording.",
    "How many different sounds can be heard?",
    "What is the number of distinct sound sources in the audio file?",
]
INSTANCE_RATIONALE = [
    "The queried event occurs 1 times on the timeline.",
    "Looking at the timeline, the queried event appears 1 times.",
    "The queried event is repeated 1 times on the timeline.",
    "On the timeline, the queried event is found 1 times.",
    "Counting on the timeline, the queried event has 1 occurrences.",
]
DISTINCT_RATIONALE = [
    "There are 1 distinct sound events on the timeline.",
    "Counting unique events, the audio contains 1 distinct sounds.",
    "The timeline shows 1 different sound events in total.",
    "On the timeline, 1 distinct sound events occur.",
    "Across the audio, there is 1 unique sound event.",
]


_CONNECTOR_WORDS = {"and", "or", "but", "with", "while", "as", "then", "the", "a", "an",
                    "of", "in", "on", "at", "for", "to", "from", "by", "is", "are", "was"}

def _fmt_short_cap(c):
    words = c.strip().rstrip('.').split()
    if len(words) > 14:
        words = words[:14]
        while words and words[-1].lower() in _CONNECTOR_WORDS:
            words.pop()
    return ' '.join(words)


def _sample_options(correct, rng):
    """Sample 4 options: correct=1 + 3 distractors from {0, 2, 3, 4, 5, 6}."""
    distractors = rng.choice([0, 2, 3, 4, 5, 6], size=3, replace=False)
    options = [int(correct)] + [int(d) for d in distractors]
    rng.shuffle(options)
    return [str(o) for o in options]


def _build_bg_track(target_idx, total_dur, rng):
    """Build background ambient track (medium difficulty)."""
    embs       = _resources["audio_embs"]
    meta       = _resources["meta"]
    is_ambient = _resources["is_ambient"]
    t_emb      = embs[target_idx]
    sim        = embs @ t_emb

    ambient_mask = is_ambient.copy()
    ambient_mask[target_idx] = False
    ambient_idxs = np.where(ambient_mask)[0]
    if len(ambient_idxs) == 0:
        return None
    bg_sim = sim[ambient_mask]
    bg_cands = ambient_idxs[(bg_sim >= BG_SIM_LO) & (bg_sim < BG_SIM_HI)]
    if len(bg_cands) == 0:
        bg_cands = ambient_idxs
    n_bg = ceil(total_dur / 9.5) + 2
    chosen_bg = rng.choice(bg_cands, size=min(n_bg, len(bg_cands)), replace=False)

    bg_clips_audio = []
    for bi in chosen_bg:
        bm = meta[bi]
        try:
            a = load_and_resample(bm["audio_path"], 0.0, bm["audio_len"])
            a = rms_normalize(a, BG_DB)
            bg_clips_audio.append(a)
        except Exception:
            pass
    if not bg_clips_audio:
        return None
    bg = crossfade_concat(bg_clips_audio)
    target_len = int(round(total_dur * TARGET_SR))
    if len(bg) < target_len:
        bg = np.tile(bg, ceil(target_len / len(bg)))
    bg = bg[:target_len]
    # gentle envelope
    t_env    = np.linspace(0, total_dur, len(bg), dtype=np.float32)
    period   = float(rng.uniform(8, 15))
    phase    = float(rng.uniform(0, 2 * np.pi))
    envelope = (1.0 + 0.10 * np.sin(2 * np.pi * t_env / period + phase)).astype(np.float32)
    return (bg * envelope).astype(np.float32)


def generate_one(args):
    idx, seed, subtask, output_dir, split = args
    rng = np.random.RandomState(seed)

    embs = _resources["audio_embs"]
    meta = _resources["meta"]
    N    = len(meta)
    is_speech = _resources["is_speech"]

    sample_id = f"rsng_{split}_{subtask}_singlemoment_{idx+1:06d}"
    wav_path = os.path.join(output_dir, "audio", split, f"{sample_id}.wav")
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)

    try:
        # 1. Pick foreground clip (non-speech preferred for cleaner counting)
        tries = 0
        while tries < 10:
            target_idx = int(rng.randint(0, N))
            if not is_speech[target_idx]:
                break
            tries += 1
        t_meta = meta[target_idx]

        # 2. Crop foreground (3-7s)
        segs = get_valid_segments(t_meta["audiocap_id"], t_meta["audio_len"])
        seg = segs[rng.randint(0, len(segs))]
        seg_dur = seg[1] - seg[0]
        crop_dur = float(rng.uniform(FG_CROP_MIN, min(FG_CROP_MAX, seg_dur)))
        if crop_dur < MIN_CROP_SEC:
            return {"sample_id": sample_id, "success": False, "error": "seg too short"}
        max_off = seg_dur - crop_dur
        crop_start = seg[0] + float(rng.uniform(0, max(0, max_off)))
        fg = load_and_resample(t_meta["audio_path"], crop_start, crop_dur)
        fg = rms_normalize(fg, FG_DB)

        # 3. Random position in 10s audio
        max_pos = AUDIO_DUR - crop_dur
        if max_pos < 0.5:
            return {"sample_id": sample_id, "success": False, "error": "fg too long"}
        # ensure not always at 0: position in [0.5, max_pos]
        fg_start = float(rng.uniform(0.5, max_pos))
        fg_end   = fg_start + crop_dur

        # 4. Background
        bg = _build_bg_track(target_idx, AUDIO_DUR, rng)
        if bg is None:
            return {"sample_id": sample_id, "success": False, "error": "no bg"}

        # 5. Mix
        audio = bg.copy()
        s_smp = int(round(fg_start * TARGET_SR))
        e_smp = s_smp + len(fg)
        if e_smp > len(audio):
            fg = fg[: len(audio) - s_smp]
            e_smp = len(audio)
        audio[s_smp:e_smp] += fg
        peak = np.abs(audio).max()
        if peak > 0.99:
            audio = audio * (0.99 / peak)

        # 6. Save WAV
        wavfile.write(wav_path, TARGET_SR, (np.clip(audio, -1, 1) * 32767).astype(np.int16))

        # 7. Annotation (V3 rationale style)
        caption_short = _fmt_short_cap(t_meta["caption"])
        timeline_line = f"{fg_start:.2f}-{fg_end:.2f}s: {caption_short}."

        if subtask == "counting_instance":
            Q_template = rng.choice(COUNTING_INSTANCE_TEMPLATES)
            Q_body = Q_template.format(X=caption_short)
            rationale = rng.choice(INSTANCE_RATIONALE)
        elif subtask == "counting_distinct":
            Q_body = rng.choice(COUNTING_DISTINCT_TEMPLATES)
            rationale = rng.choice(DISTINCT_RATIONALE)
        else:
            return {"sample_id": sample_id, "success": False, "error": f"unknown subtask {subtask}"}

        # Options (always include 1)
        options = _sample_options(1, rng)
        Q_full = f"{Q_body} Please choose the answer from the following options: {options}. Output the thinking process in <think> </think> and final answer in <answer> </answer>."

        text = f"<think>\n{timeline_line} {rationale}\n</think>\n<answer>1</answer>"

        return {
            "recipe_id": sample_id,
            "sample_id": sample_id,
            "success": True,
            "task": "reasoning_counting",
            "subtask": subtask,
            "path": wav_path,
            "total_duration": float(AUDIO_DUR),
            "Q": Q_full,
            "text": text,
            "options": options,
            "target_caption": t_meta["caption"],
            "target_span": [round(fg_start, 3), round(fg_end, 3)],
        }
    except Exception as e:
        return {"sample_id": sample_id, "success": False, "error": str(e)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_distinct", type=int, default=400)
    p.add_argument("--n_instance", type=int, default=400)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", type=str,
                   default="/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Reasoning_v1_singlemoment")
    p.add_argument("--split", type=str, default="train")
    args = p.parse_args()

    rng = np.random.RandomState(args.seed)
    seeds_d = rng.randint(0, 2**31, size=args.n_distinct)
    seeds_i = rng.randint(0, 2**31, size=args.n_instance)
    worker_args = (
        [(i, int(seeds_d[i]), "counting_distinct", args.output_dir, args.split) for i in range(args.n_distinct)] +
        [(i, int(seeds_i[i]), "counting_instance", args.output_dir, args.split) for i in range(args.n_instance)]
    )

    print(f"Generating {len(worker_args)} samples with {args.workers} workers...")
    with mp.Pool(processes=args.workers, initializer=init_worker,
                 initargs=(EMBS_DIR, SEG_CACHE, TRAIN_JSON)) as pool:
        from tqdm import tqdm
        results = list(tqdm(pool.imap(generate_one, worker_args, chunksize=4), total=len(worker_args)))

    succ = [r for r in results if r["success"]]
    fail = [r for r in results if not r["success"]]
    print(f"\nSuccess: {len(succ)}, Failed: {len(fail)}")
    for f in fail[:3]: print(f"  FAIL: {f.get('error')}")

    # Save metadata (without success key)
    cleaned = [{k: v for k, v in r.items() if k != "success"} for r in succ]
    out_path = os.path.join(args.output_dir, f"single_moment_counting_{args.split}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"annotation": cleaned}, open(out_path, "w"), indent=2, ensure_ascii=False)
    print(f"Saved → {out_path}")

    # Distribution
    from collections import Counter
    print("Per subtask:", Counter(r["subtask"] for r in succ))


if __name__ == "__main__":
    main()
