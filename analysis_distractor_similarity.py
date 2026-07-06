"""
Compute CLAP cosine similarity between target event and other events
within the same audio clip (TUTSE2017 + UNAV100).
"""
import json, re, os
import numpy as np
import torch
import librosa
from collections import defaultdict
import laion_clap

# ── Load CLAP ──────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
model = laion_clap.CLAP_Module(enable_fusion=False, device=device)
model.load_ckpt()  # downloads 630k-audioset checkpoint

def get_audio_embedding(audio_np, sr=16000):
    """Get CLAP audio embedding for a numpy array segment."""
    if sr != 48000:
        audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=48000)
    audio_tensor = torch.tensor(audio_np).unsqueeze(0).float()
    with torch.no_grad():
        emb = model.get_audio_embedding_from_data(x=audio_tensor, use_tensor=True)
    return emb.squeeze(0).cpu().numpy()

def parse_timestamps(text):
    """Parse all (start, end) from annotation text."""
    return [(float(s), float(e)) for s, e in
            re.findall(r'(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*seconds?', text)]

def extract_segment_avg(audio, sr, timestamps):
    """Average audio across multiple timestamp occurrences of the same event."""
    segments = []
    for s, e in timestamps:
        s_idx = int(s * sr)
        e_idx = int(e * sr)
        seg = audio[s_idx:e_idx]
        if len(seg) > sr * 0.5:  # at least 0.5s
            segments.append(seg)
    if not segments:
        return None
    # Use first occurrence (or could average embeddings)
    return segments[0]

def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

# ── Process dataset ─────────────────────────────────────────────────────────
def process_dataset(ann_path, path_remap=None, dataset_name=""):
    d = json.load(open(ann_path))
    ann = d['annotation'] if 'annotation' in d else d

    path2items = defaultdict(list)
    for a in ann:
        p = a['path']
        if path_remap:
            for old, new in path_remap.items():
                p = p.replace(old, new)
        a = dict(a, path=p)
        path2items[p].append(a)

    results = []
    for path, items in path2items.items():
        # Need 2+ distinct events
        unique_qs = list({it['Q']: it for it in items}.values())
        if len(unique_qs) < 2:
            continue
        if not os.path.exists(path):
            continue

        try:
            audio, sr = librosa.load(path, sr=16000, mono=True)
        except Exception as e:
            print(f"  Skip {path}: {e}")
            continue

        # Get embeddings per event
        event_embs = {}
        for item in unique_qs:
            ts = parse_timestamps(item['text'])
            if not ts:
                continue
            seg = extract_segment_avg(audio, sr, ts)
            if seg is None:
                continue
            emb = get_audio_embedding(seg, sr=16000)
            event_embs[item['Q']] = emb

        if len(event_embs) < 2:
            continue

        # Pairwise similarity between all events in this clip
        qs = list(event_embs.keys())
        for i in range(len(qs)):
            for j in range(i+1, len(qs)):
                sim = cosine_sim(event_embs[qs[i]], event_embs[qs[j]])
                results.append({
                    'path': path,
                    'event_a': qs[i][:60],
                    'event_b': qs[j][:60],
                    'similarity': sim
                })

    sims = [r['similarity'] for r in results]
    print(f"\n=== {dataset_name} ===")
    print(f"클립 수: {len(path2items)}, pairwise pairs: {len(results)}")
    if sims:
        print(f"similarity  mean={np.mean(sims):.3f}  std={np.std(sims):.3f}")
        print(f"            min={np.min(sims):.3f}  max={np.max(sims):.3f}")
        print(f"sim > 0.8: {sum(1 for s in sims if s > 0.8)} ({100*sum(1 for s in sims if s>0.8)/len(sims):.1f}%)")
        print(f"sim > 0.7: {sum(1 for s in sims if s > 0.7)} ({100*sum(1 for s in sims if s>0.7)/len(sims):.1f}%)")
        print(f"sim > 0.6: {sum(1 for s in sims if s > 0.6)} ({100*sum(1 for s in sims if s>0.6)/len(sims):.1f}%)")

        # Show hardest pairs
        print("\nTop-5 most similar pairs (hardest distractors):")
        for r in sorted(results, key=lambda x: -x['similarity'])[:5]:
            print(f"  sim={r['similarity']:.3f}  A: {r['event_a']}")
            print(f"                              B: {r['event_b']}")

    return results

# ── Run ─────────────────────────────────────────────────────────────────────
all_results = []

r1 = process_dataset(
    '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/tutse2017/tut2017_test_reformatted.json',
    path_remap={'/mnt/storage/avqa/workspace/AudioMR/_DATASET/tutse2017':
                '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/tutse2017'},
    dataset_name="TUTSE2017"
)
all_results.extend(r1)

r2 = process_dataset(
    '/home1/irteam/Qwen2Audio-GRPO/_DATASETS/unav100-subset/unav100-subset_reformatted.json',
    path_remap={'/home/irteam': '/home1/irteam'},
    dataset_name="UNAV100"
)
all_results.extend(r2)

# Combined
sims = [r['similarity'] for r in all_results]
if sims:
    print(f"\n=== COMBINED ===")
    print(f"Total pairs: {len(sims)}")
    print(f"mean={np.mean(sims):.3f}  std={np.std(sims):.3f}")
    print(f"sim > 0.7: {100*sum(1 for s in sims if s>0.7)/len(sims):.1f}%")
    print(f"sim > 0.8: {100*sum(1 for s in sims if s>0.8)/len(sims):.1f}%")
