#!/usr/bin/env python3
"""
Compute CLAP audio + text embeddings for all AudioCaps train clips.
Multi-GPU: each worker handles a shard of clips.

Usage (4 GPUs in parallel):
    python compute_clap_embeddings.py --gpu 0 --total_gpus 4 &
    python compute_clap_embeddings.py --gpu 1 --total_gpus 4 &
    python compute_clap_embeddings.py --gpu 2 --total_gpus 4 &
    python compute_clap_embeddings.py --gpu 3 --total_gpus 4 &

Or use the launcher:
    python compute_clap_embeddings.py --launch --total_gpus 4 --gpu_ids 4,5,6,7
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import torch
import scipy.signal
import scipy.io.wavfile as wavfile
from pathlib import Path
from tqdm import tqdm
from transformers import ClapModel, ClapProcessor

TRAIN_JSON     = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/train.json"
OUTPUT_DIR     = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/embeddings"
MODEL_ID       = "laion/larger_clap_general"
CLAP_SR        = 48000
AUDIO_BATCH    = 128   # H200 has plenty of VRAM
TEXT_BATCH     = 1024


# ── Audio loading ──────────────────────────────────────────────────────────

def load_audio_48k(path: str) -> np.ndarray:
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


# ── Shard worker ───────────────────────────────────────────────────────────

def run_shard(items, gpu_idx, shard_id, total_gpus):
    """Process one shard on gpu_idx (local index within CUDA_VISIBLE_DEVICES)."""
    out_audio = os.path.join(OUTPUT_DIR, f"shard_{shard_id:02d}_audio.npy")
    out_ids   = os.path.join(OUTPUT_DIR, f"shard_{shard_id:02d}_ids.json")
    ckpt      = out_audio + ".ckpt.npz"

    if os.path.exists(out_audio) and os.path.exists(out_ids):
        print(f"[GPU{shard_id}] Already done, skipping.")
        return

    device = torch.device(f"cuda:{gpu_idx}")
    print(f"[GPU{shard_id}] Loading CLAP on {device} ({len(items)} clips)...")
    model     = ClapModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = ClapProcessor.from_pretrained(MODEL_ID)

    n    = len(items)
    embs = np.zeros((n, 512), dtype=np.float32)
    ids  = [it["audiocap_id"] for it in items]

    # Resume from checkpoint
    start = 0
    if os.path.exists(ckpt):
        c = np.load(ckpt)
        embs  = c["embs"]
        start = int(c["done"])
        print(f"[GPU{shard_id}] Resuming from {start}/{n}")

    with torch.no_grad():
        for i in tqdm(range(start, n, AUDIO_BATCH),
                      desc=f"GPU{shard_id} audio", position=shard_id):
            batch = items[i : i + AUDIO_BATCH]
            audios, valid = [], []
            for j, it in enumerate(batch):
                try:
                    audios.append(load_audio_48k(it["audio_path"]))
                    valid.append(j)
                except Exception as e:
                    print(f"[GPU{shard_id}] SKIP {it['audio_path']}: {e}")

            if not audios:
                continue

            inp = processor(audio=audios, return_tensors="pt",
                            sampling_rate=CLAP_SR, padding=True).to(device)
            out = model.get_audio_features(**inp)
            out = out / out.norm(dim=-1, keepdim=True)
            for k, j in enumerate(valid):
                embs[i + j] = out[k].cpu().float().numpy()

            np.savez(ckpt, embs=embs, done=i + AUDIO_BATCH)

    np.save(out_audio, embs)
    with open(out_ids, "w") as f:
        json.dump(ids, f)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    print(f"[GPU{shard_id}] Done audio → {out_audio}")


def compute_text_embeddings(items, device):
    """Text embeddings (fast, single GPU is enough)."""
    out_text = os.path.join(OUTPUT_DIR, "clap_text_embs.npy")
    out_meta = os.path.join(OUTPUT_DIR, "clap_meta.json")
    if os.path.exists(out_text):
        print(f"Text embs already exist: {out_text}")
        return

    print(f"Computing text embeddings ({len(items)} captions) on {device}...")
    model     = ClapModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = ClapProcessor.from_pretrained(MODEL_ID)
    captions  = [it["caption"] for it in items]
    n = len(captions)
    embs = np.zeros((n, 512), dtype=np.float32)

    with torch.no_grad():
        for i in tqdm(range(0, n, TEXT_BATCH), desc="Text emb"):
            batch = captions[i : i + TEXT_BATCH]
            inp = processor(text=batch, return_tensors="pt",
                            padding=True, truncation=True, max_length=77).to(device)
            out = model.get_text_features(**inp)
            out = out / out.norm(dim=-1, keepdim=True)
            embs[i : i + len(batch)] = out.cpu().float().numpy()

    np.save(out_text, embs)
    with open(out_meta, "w") as f:
        json.dump(items, f)
    print(f"Text embs → {out_text}")


def merge_shards(all_items, total_gpus):
    """Merge per-GPU shards into single arrays."""
    out_audio = os.path.join(OUTPUT_DIR, "clap_audio_embs.npy")
    if os.path.exists(out_audio):
        print(f"Merged audio embs already exist: {out_audio}")
        return

    print("Merging shards...")
    n = len(all_items)
    audio_embs = np.zeros((n, 512), dtype=np.float32)
    id_to_idx  = {it["audiocap_id"]: i for i, it in enumerate(all_items)}

    for shard_id in range(total_gpus):
        shard_audio = os.path.join(OUTPUT_DIR, f"shard_{shard_id:02d}_audio.npy")
        shard_ids   = os.path.join(OUTPUT_DIR, f"shard_{shard_id:02d}_ids.json")
        if not os.path.exists(shard_audio):
            print(f"  WARNING: shard {shard_id} missing, skipping")
            continue
        embs = np.load(shard_audio)
        ids  = json.load(open(shard_ids))
        for j, aid in enumerate(ids):
            idx = id_to_idx.get(aid)
            if idx is not None:
                audio_embs[idx] = embs[j]
        print(f"  shard {shard_id}: {len(ids)} clips merged")

    np.save(out_audio, audio_embs)
    print(f"Merged → {out_audio}  shape={audio_embs.shape}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch",      action="store_true",
                        help="Launch all GPU workers as subprocesses")
    parser.add_argument("--merge",       action="store_true",
                        help="Merge shards after all workers finish")
    parser.add_argument("--text_only",   action="store_true",
                        help="Only compute text embeddings (fast, single GPU)")
    parser.add_argument("--gpu",         type=int, default=0,
                        help="Local CUDA device index (0=first visible GPU)")
    parser.add_argument("--shard_id",    type=int, default=None,
                        help="Shard index (defaults to --gpu if not set)")
    parser.add_argument("--total_gpus",  type=int, default=4)
    parser.add_argument("--gpu_ids",     type=str, default="4,5,6,7",
                        help="Physical GPU IDs to use (comma-separated)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(TRAIN_JSON) as f:
        all_items = json.load(f)
    print(f"Total clips: {len(all_items)}")

    if args.launch:
        gpu_ids = [int(x) for x in args.gpu_ids.split(",")]
        total   = len(gpu_ids)
        procs   = []
        for local_idx, gpu_id in enumerate(gpu_ids):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            cmd = [sys.executable, __file__,
                   "--gpu", "0",           # each subprocess sees only 1 GPU as cuda:0
                   "--shard_id", str(local_idx),
                   "--total_gpus", str(total)]
            log = open(os.path.join(OUTPUT_DIR, f"shard_{local_idx:02d}.log"), "w")
            p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
            procs.append((p, log))
            print(f"Launched shard {local_idx} on GPU {gpu_id} (PID {p.pid})")

        # Also compute text embeddings on first GPU (fast, ~30s)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
        cmd = [sys.executable, __file__, "--merge",
               "--total_gpus", str(total), "--gpu_ids", args.gpu_ids]
        # Wait for all workers, then merge
        print("\nWaiting for all GPU workers...")
        for p, log in procs:
            p.wait()
            log.close()
        print("All workers done. Merging...")
        # Merge in-process
        merge_shards(all_items, total)
        # Text embeddings
        device = torch.device("cuda:0")
        env2 = {"CUDA_VISIBLE_DEVICES": str(gpu_ids[0])}
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
        compute_text_embeddings(all_items, torch.device("cuda:0"))
        print("\nAll done!")
        return

    if args.merge:
        merge_shards(all_items, args.total_gpus)
        return

    if args.text_only:
        compute_text_embeddings(all_items, torch.device("cuda:0"))
        return

    # Worker mode: process one shard
    shard_id = args.shard_id if args.shard_id is not None else args.gpu
    total    = args.total_gpus
    shard    = [it for i, it in enumerate(all_items) if i % total == shard_id]
    print(f"Shard {shard_id}/{total}: {len(shard)} clips")
    run_shard(shard, args.gpu, shard_id, total)


if __name__ == "__main__":
    main()
