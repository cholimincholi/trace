#!/usr/bin/env python3
"""
Compute CLAP embeddings for AudioCaps val split (2223 clips).
Single GPU, runs in ~10 minutes.

Usage:
    CUDA_VISIBLE_DEVICES=0 python compute_clap_embeddings_val.py
"""
import json, os
import numpy as np
import torch
import scipy.signal
import scipy.io.wavfile as wavfile
import librosa
from tqdm import tqdm
from transformers import ClapModel, ClapProcessor

VAL_JSON   = "/home/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/val.json"
OUTPUT_DIR = "/home/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/embeddings_val"
MODEL_ID   = "laion/larger_clap_general"
CLAP_SR    = 48000
AUDIO_BATCH = 64
TEXT_BATCH  = 512
TOP_DB      = 25
MIN_DUR     = 1.0


def load_audio_48k(path):
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.float64:
        data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != CLAP_SR:
        from math import gcd
        g = gcd(CLAP_SR, sr)
        data = scipy.signal.resample_poly(data, CLAP_SR // g, sr // g).astype(np.float32)
    return data


def get_segments_librosa(path, audio_len):
    """Non-silent segments via librosa (matches train pipeline)."""
    try:
        y, sr = librosa.load(path, sr=16000, mono=True)
        intervals = librosa.effects.split(y, top_db=TOP_DB)
        segs = []
        for s, e in intervals:
            dur = (e - s) / sr
            if dur >= MIN_DUR:
                segs.append([round(s / sr, 3), round(e / sr, 3)])
        if not segs:
            segs = [[0.0, round(audio_len, 3)]]
        return segs
    except Exception:
        return [[0.0, round(audio_len, 3)]]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading val annotations: {VAL_JSON}")
    items = json.load(open(VAL_JSON))
    print(f"  {len(items)} clips")

    # Filter to existing audio
    items = [it for it in items if os.path.exists(it["audio_path"])]
    print(f"  {len(items)} with audio found")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Loading CLAP model: {MODEL_ID}")
    model     = ClapModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = ClapProcessor.from_pretrained(MODEL_ID)

    # ── Audio embeddings ──────────────────────────────────────────────────
    out_audio = os.path.join(OUTPUT_DIR, "val_clap_audio_embs.npy")
    if not os.path.exists(out_audio):
        print("\nComputing audio embeddings...")
        audio_embs = []
        valid_items = []
        for i in tqdm(range(0, len(items), AUDIO_BATCH)):
            batch = items[i : i + AUDIO_BATCH]
            audios, ok = [], []
            for it in batch:
                try:
                    audios.append(load_audio_48k(it["audio_path"]))
                    ok.append(it)
                except Exception as e:
                    print(f"  skip {it['audio_path']}: {e}")
            if not audios:
                continue
            inputs = processor(audios=audios, return_tensors="pt", sampling_rate=CLAP_SR,
                               padding=True).to(device)
            with torch.no_grad():
                emb = model.get_audio_features(**inputs)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            audio_embs.append(emb.cpu().float().numpy())
            valid_items.extend(ok)
        items = valid_items
        audio_embs = np.concatenate(audio_embs, axis=0)
        np.save(out_audio, audio_embs)
        print(f"  Saved {audio_embs.shape} → {out_audio}")
    else:
        audio_embs = np.load(out_audio)
        print(f"Audio embs already exist: {audio_embs.shape}")

    # ── Text embeddings ───────────────────────────────────────────────────
    out_text = os.path.join(OUTPUT_DIR, "val_clap_text_embs.npy")
    if not os.path.exists(out_text):
        print("\nComputing text embeddings...")
        captions = [it["caption"] for it in items]
        text_embs = []
        for i in tqdm(range(0, len(captions), TEXT_BATCH)):
            batch = captions[i : i + TEXT_BATCH]
            inputs = processor(text=batch, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                emb = model.get_text_features(**inputs)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            text_embs.append(emb.cpu().float().numpy())
        text_embs = np.concatenate(text_embs, axis=0)
        np.save(out_text, text_embs)
        print(f"  Saved {text_embs.shape} → {out_text}")
    else:
        text_embs = np.load(out_text)
        print(f"Text embs already exist: {text_embs.shape}")

    # ── Segment cache ─────────────────────────────────────────────────────
    out_segs = os.path.join(OUTPUT_DIR, "val_segments_cache.json")
    if not os.path.exists(out_segs):
        print("\nComputing librosa segments...")
        seg_cache = {}
        for it in tqdm(items):
            segs = get_segments_librosa(it["audio_path"], it["audio_len"])
            seg_cache[str(it["audiocap_id"])] = segs
        with open(out_segs, "w") as f:
            json.dump(seg_cache, f)
        print(f"  Saved {len(seg_cache)} entries → {out_segs}")
    else:
        print(f"Segment cache already exists: {out_segs}")

    # ── Meta ──────────────────────────────────────────────────────────────
    out_meta = os.path.join(OUTPUT_DIR, "val_clap_meta.json")
    meta = [{
        "audiocap_id": it["audiocap_id"],
        "caption":     it["caption"],
        "audio_path":  it["audio_path"],
        "audio_len":   it["audio_len"],
    } for it in items]
    with open(out_meta, "w") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"\nMeta saved: {len(meta)} clips → {out_meta}")
    print("\nDone.")


if __name__ == "__main__":
    main()
