#!/usr/bin/env python3
"""
AudioCapsConcat builder with difficulty-based distractor selection.

Usage:
    # Quick quality check (200 samples)
    python build_audiocaps_concat.py --n_samples 200 --workers 8 \
        --output_dir AudioCapsConcat_v3 --split train

    # Full build with long targets mixed in (recommended)
    python build_audiocaps_concat.py --n_samples 30000 --workers 32 \
        --output_dir AudioCapsConcat_v4 --split train \
        --mode_ratio single:0.7,long:0.3

    # Naive build (no audio_sim filtering — retrieval baseline)
    python build_audiocaps_concat.py --n_samples 30000 --workers 32 \
        --output_dir AudioCapsConcat_Naive --split train --naive
"""
import argparse, json, os, random, re
import multiprocessing as mp
from pathlib import Path
from math import gcd, ceil

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal
from tqdm import tqdm

# ── Paths ────────────────────────────────────────────────────────────────────
EMBS_DIR     = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/embeddings"
SEG_CACHE    = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/embeddings/segments_cache_full.json"
TRAIN_JSON   = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/train.json"

VAL_EMBS_DIR  = "/home/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/embeddings_val"
VAL_SEG_CACHE = "/home/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/embeddings_val/val_segments_cache.json"
VAL_ANN_JSON  = "/home/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/val.json"

# ── caption_type clip filter (TAG: exclude sequential+multi_listed / TAR: single_pure only) ──
CAPTYPE_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCaps/annotation/caption_type"
def _captype_ids(name):
    return set(x["audiocap_id"] for x in json.load(open(os.path.join(CAPTYPE_DIR, name + ".json"))))
def build_allowed_mask(meta, clip_filter):
    """bool mask over meta clips for a caption_type filter."""
    N = len(meta)
    if not clip_filter or clip_filter == "none":
        return np.ones(N, dtype=bool)
    if clip_filter == "tar":          # reasoning: single-sound clips only -> clean count
        allowed = _captype_ids("single_pure")
        return np.array([m["audiocap_id"] in allowed for m in meta], dtype=bool)
    if clip_filter == "tar_strict":   # TRUE single-SOURCE: single_pure caption with no
        # multi-source connector (and/comma/with/while/as). single_pure alone is a
        # single-TIMEPOINT class, not single-SOURCE -> "car and dog" leaks in and is
        # counted as 1 distinct, corrupting distinct-counting gt. This filter keeps
        # only captions that describe one source so 1 clip == 1 distinct type.
        import re as _re
        allowed = _captype_ids("single_pure")
        _conn = _re.compile(r"\band\b|,|\bwith\b|\bwhile\b|\bas\b|\bfollowed\b|\bthen\b|\bplus\b|\bover\b|\bamid\b", _re.I)
        def _ok(m):
            return (m["audiocap_id"] in allowed
                    and not _conn.search(m.get("caption", "")))
        return np.array([_ok(m) for m in meta], dtype=bool)
    if clip_filter == "tag":          # grounding: drop within-clip-temporal (sequential/multi)
        banned = _captype_ids("sequential") | _captype_ids("multi_listed")
        return np.array([m["audiocap_id"] not in banned for m in meta], dtype=bool)
    raise ValueError(f"unknown clip_filter {clip_filter}")

# ── Audio config ─────────────────────────────────────────────────────────────
TARGET_SR      = 16000
FG_DB          = -20.0    # foreground RMS level
BG_DB          = -35.0    # background RMS level (= FG - 15dB)
FADE_MS        = 15       # fade-in/out ms at clip boundaries
CROSSFADE_MS   = 500      # crossfade between background clips

# ── Difficulty thresholds (audio cosine sim) ─────────────────────────────────
SIM_THRESHOLDS = {
    "easy":   (0.00, 0.30),
    "medium": (0.30, 0.60),
    "hard":   (0.60, 0.95),   # > 0.95 = nearly identical, exclude
}
MIN_CROP_SEC   = 1.0
BG_SAME_SIM    = 0.50   # bg sim > this → same_class
BG_DIFF_SIM    = 0.20   # bg sim < this → unrelated
CAP_SIM_MAX    = 0.50   # caption sim upper bound for distractors (ensures query uniqueness)

# ── Long mode config ─────────────────────────────────────────────────────────
LONG_N_MERGE_MIN  = 2      # merge 2~3 clips as one long target
LONG_N_MERGE_MAX  = 3
LONG_MERGE_SIM_LO = 0.40   # merged clips should be acoustically similar to anchor
LONG_MERGE_SIM_HI = 0.92   # avoid near-duplicates
LONG_MIN_SEC      = 12.0   # minimum merged target duration
LONG_MAX_SEC      = 30.0   # maximum merged target duration
LONG_CROP_MIN_SEC = 4.0    # minimum crop per clip in long mode


# ── Global shared resources (loaded once per worker pool) ────────────────────
_resources = {}

def init_worker(embs_dir, seg_cache_path, ann_json, use_val=False, fine_mode=False, clip_filter=None):
    global _resources
    _resources["fine_mode"] = fine_mode
    if use_val:
        # Val pool: use val_clap_* files, no clip_labels (BG forced to none)
        _resources["audio_embs"] = np.load(os.path.join(embs_dir, "val_clap_audio_embs.npy"))
        _resources["text_embs"]  = np.load(os.path.join(embs_dir, "val_clap_text_embs.npy"))
        _resources["meta"]       = json.load(open(os.path.join(embs_dir, "val_clap_meta.json")))
        _resources["seg_cache"]  = json.load(open(seg_cache_path))
        N = len(_resources["meta"])
        _resources["is_speech"]  = np.zeros(N, dtype=bool)
        _resources["is_ambient"] = np.zeros(N, dtype=bool)
    else:
        _resources["audio_embs"] = np.load(os.path.join(embs_dir, "clap_audio_embs.npy"))
        _resources["text_embs"]  = np.load(os.path.join(embs_dir, "clap_text_embs.npy"))
        labels = json.load(open(os.path.join(embs_dir, "clip_labels.json")))
        _resources["is_speech"]  = np.array(labels["is_speech"],  dtype=bool)
        _resources["is_ambient"] = np.array(labels["is_ambient"], dtype=bool)
        _resources["meta"]       = json.load(open(os.path.join(embs_dir, "clap_meta.json")))
        _resources["seg_cache"]  = json.load(open(seg_cache_path))
    _resources["id2idx"] = {m["audiocap_id"]: i for i, m in enumerate(_resources["meta"])}
    # caption_type clip filter mask (shared by grounding & reasoning generators)
    mask = build_allowed_mask(_resources["meta"], clip_filter)
    _resources["allowed_mask"] = mask
    _resources["allowed_idxs"] = np.where(mask)[0]
    print(f"  [clip_filter={clip_filter}] allowed clips: {int(mask.sum())}/{len(mask)}", flush=True)


# ── Audio helpers ─────────────────────────────────────────────────────────────

def load_and_resample(path: str, crop_start: float, crop_dur: float) -> np.ndarray:
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.float64:
        data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)

    # Crop
    s = int(round(crop_start * sr))
    e = int(round((crop_start + crop_dur) * sr))
    data = data[s : min(e, len(data))]

    # Resample to TARGET_SR
    if sr != TARGET_SR:
        g = gcd(TARGET_SR, sr)
        data = scipy.signal.resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
    return data


def rms_normalize(audio: np.ndarray, target_db: float) -> np.ndarray:
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-8:
        return audio
    return audio * (10 ** (target_db / 20) / rms)


def apply_fade(audio: np.ndarray) -> np.ndarray:
    n = int(FADE_MS * TARGET_SR / 1000)
    if len(audio) < n * 2:
        return audio
    audio = audio.copy()
    audio[:n]  *= np.linspace(0, 1, n, dtype=np.float32)
    audio[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return audio


def make_silence(dur: float, rng: np.random.RandomState) -> np.ndarray:
    n = int(round(dur * TARGET_SR))
    noise = rng.randn(n).astype(np.float32) * 0.001
    return noise


def crossfade_concat(clips: list) -> np.ndarray:
    """Concatenate clips with crossfade overlap."""
    cf = int(CROSSFADE_MS * TARGET_SR / 1000)
    if not clips:
        return np.zeros(0, dtype=np.float32)
    result = clips[0].copy()
    for clip in clips[1:]:
        if len(result) < cf or len(clip) < cf:
            result = np.concatenate([result, clip])
            continue
        fade_out = np.linspace(1, 0, cf, dtype=np.float32)
        fade_in  = np.linspace(0, 1, cf, dtype=np.float32)
        result[-cf:] *= fade_out
        clip_copy = clip.copy()
        clip_copy[:cf] *= fade_in
        result[-cf:] += clip_copy[:cf]
        result = np.concatenate([result, clip_copy[cf:]])
    return result


# ── Segment helpers ───────────────────────────────────────────────────────────

def get_valid_segments(audiocap_id: int, audio_len: float) -> list:
    """Return list of (start, end) from segments_cache or full clip."""
    segs = _resources["seg_cache"].get(str(audiocap_id), None)
    if segs is None:
        return [(0.0, audio_len)]
    # Support both [{"start":x,"end":y},...] and [[x,y],...] formats
    def _se(s):
        return (s["start"], s["end"]) if isinstance(s, dict) else (s[0], s[1])
    valid = [_se(s) for s in segs if _se(s)[1] - _se(s)[0] >= MIN_CROP_SEC]
    if not valid:
        return [(0.0, audio_len)]
    return valid


def crop_from_segment(seg_start: float, seg_end: float,
                      rng: np.random.RandomState,
                      fine: bool = False) -> tuple:
    """Randomly crop within a segment.

    fine=False (legacy): uniform crop in [40% of seg, full seg]; median ~6s.
    fine=True (CASTELLA-aligned): bias toward 1-5s crops; ~75% are 1-5s.
    """
    seg_dur = seg_end - seg_start
    if fine:
        # Mixture biased to shorter events.
        # 75% probability: short crop 1-5s; 25%: 5-10s
        if rng.uniform() < 0.75:
            target = rng.uniform(1.0, min(5.0, seg_dur))
        else:
            target = rng.uniform(5.0, min(10.0, seg_dur))
        crop_dur = max(MIN_CROP_SEC, min(target, seg_dur))
    else:
        min_dur = max(MIN_CROP_SEC, seg_dur * 0.4)
        max_dur = seg_dur
        crop_dur = rng.uniform(min_dur, max_dur)
    max_offset = seg_dur - crop_dur
    offset = rng.uniform(0, max(0, max_offset))
    return seg_start + offset, crop_dur


# ── Core sample generator ─────────────────────────────────────────────────────

def _build_long_target(target_idx, rng):
    """Pick anchor + 1~2 similar clips, return (merged_audio, merged_dur, caption).
    All clips cropped to at least LONG_CROP_MIN_SEC and hard-concatenated."""
    embs = _resources["audio_embs"]
    meta = _resources["meta"]
    N    = len(meta)

    n_merge = rng.randint(LONG_N_MERGE_MIN, LONG_N_MERGE_MAX + 1)
    t_emb   = embs[target_idx]
    sim     = embs @ t_emb

    # Find acoustically similar clips (not the anchor itself)
    merge_mask = (sim >= LONG_MERGE_SIM_LO) & (sim < LONG_MERGE_SIM_HI)
    merge_mask[target_idx] = False
    merge_candidates = np.where(merge_mask)[0]

    if len(merge_candidates) < n_merge - 1:
        merge_candidates = np.array([i for i in range(N) if i != target_idx])

    extra_idxs = rng.choice(merge_candidates,
                             size=min(n_merge - 1, len(merge_candidates)),
                             replace=False)
    all_idxs = [target_idx] + list(extra_idxs)
    rng.shuffle(all_idxs)

    parts, total_dur = [], 0.0
    for ti in all_idxs:
        tm = meta[ti]
        segs = get_valid_segments(tm["audiocap_id"], tm["audio_len"])
        seg  = segs[rng.randint(0, len(segs))]
        seg_dur = seg[1] - seg[0]
        crop_dur = rng.uniform(max(LONG_CROP_MIN_SEC, seg_dur * 0.6), seg_dur)
        crop_start = rng.uniform(seg[0], max(seg[0], seg[1] - crop_dur))
        try:
            a = load_and_resample(tm["audio_path"], crop_start, crop_dur)
            a = rms_normalize(a, FG_DB)
            parts.append(a)
            total_dur += len(a) / TARGET_SR
        except Exception:
            pass

    if not parts:
        return None, 0.0

    merged = np.concatenate(parts)
    anchor_caption = meta[target_idx]["caption"]
    return merged, len(merged) / TARGET_SR, anchor_caption


# ── Meaningful background bed (poly grounding) — ported from build_reasoning ──
# Lay 1-2 meaningful continuous sounds UNDER the grounding audio at variable spans
# so the target must be located AMID an audible overlapping background (polyphony).
# Faint unrelated bg (BG_DB, the existing bg_clips) stays the meaningless tier.
BED_PROB      = float(os.environ.get("BED_PROB", "0.15"))  # poly rate = AudioCaps meaningful-simultaneous (~15%)
# Orthogonal polyphony: fraction of samples whose events OVERLAP concurrently
# (partial overlap, distinct onsets) instead of sequential placement. Applied
# across ALL modes (realism). Targets grounding/counting under overlap (MMAU gap).
POLY_RATIO    = float(os.environ.get("POLY_RATIO", "0"))
BED_DB        = -26.0
BED_MIN_SEC   = 6.0
AUDIO_SIM_MIN = 0.70
_MEANINGFUL_AMBIENT_RE = re.compile(
    r"\b(rain|wind|water|stream|river|ocean|wave|engine|motor|machine|mechan|traffic"
    r"|hum|buzz|drone|fan|whir|idl|fire|crackl|sizzl|boil|shower|crowd|chatter|murmur"
    r"|applause|cheer|music|song|melod|guitar|piano|drum|violin|orchestr|insect|cricket"
    r"|bird|surf|waterfall|helicopter|aircraft|airplane|propeller|train)\b", re.I)


def _meaningful_ambient_idxs():
    cached = _resources.get("meaningful_ambient_idxs")
    if cached is not None:
        return cached
    is_ambient = _resources["is_ambient"]; meta = _resources["meta"]
    idxs = np.array([i for i in np.where(is_ambient)[0]
                     if _MEANINGFUL_AMBIENT_RE.search(meta[int(i)].get("caption", ""))],
                    dtype=np.int64)
    _resources["meaningful_ambient_idxs"] = idxs
    return idxs


def _pick_meaningful_ambient(target_idx, rng):
    pool = _meaningful_ambient_idxs()
    if len(pool) == 0:
        return None
    embs = _resources["audio_embs"]
    cand = pool[(embs[pool] @ embs[target_idx]) < 0.35]   # unrelated to target
    if len(cand) == 0:
        return None
    return int(cand[rng.randint(0, len(cand))])


def _pick_similar_meaningful(seed_idx, target_idx, rng):
    """Different but similar (audio sim >= AUDIO_SIM_MIN) for multi-sound background."""
    pool = _meaningful_ambient_idxs()
    if len(pool) == 0:
        return None
    embs = _resources["audio_embs"]
    ss = embs[pool] @ embs[seed_idx]; st = embs[pool] @ embs[target_idx]
    cand = pool[(ss >= AUDIO_SIM_MIN) & (ss < 0.99) & (st < 0.35)]
    cand = cand[cand != seed_idx]
    if len(cand) == 0:
        return None
    return int(cand[rng.randint(0, len(cand))])


def _one_bed_component(seed_idx, target_len, rng):
    """One coherent background sound: random crop (>=6s) of the seed clip, loop/crop
    to target_len, normalize to BED_DB. Returns (audio, caption, audiocap_id) or None."""
    m = _resources["meta"][seed_idx]
    alen = float(m.get("audio_len", 10.0))
    cd = float(rng.uniform(6.0, min(15.0, alen))) if alen > 6.0 else alen
    cs = float(rng.uniform(0.0, max(0.0, alen - cd)))
    try:
        a = load_and_resample(m["audio_path"], cs, cd)
    except Exception:
        return None
    if a is None or len(a) == 0:
        return None
    if len(a) < target_len:
        a = np.tile(a, ceil(target_len / len(a)))
    a = rms_normalize(a[:target_len], BED_DB)
    return a, m["caption"], m["audiocap_id"]


def _apply_bed(fg_audio, event_layout, target_idx, rng):
    """With prob BED_PROB, lay 1-2 meaningful background sounds (1st random, 2nd
    different-but-similar) under fg_audio at variable spans; append to event_layout
    as 'b' entries. Returns mixed audio."""
    if rng.random() >= BED_PROB:
        return fg_audio
    total = len(fg_audio)
    seed = _pick_meaningful_ambient(target_idx, rng)
    if seed is None:
        return fg_audio
    built = _one_bed_component(seed, total, rng)   # additive, FULL-SPAN continuous background
    if built is None:
        return fg_audio
    bed, cap, acid = built
    mixed = fg_audio.copy()
    mixed[:len(bed)] += bed[:total]
    peak = np.abs(mixed).max()
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    event_layout.append({"tag": "b", "start": 0.0,
                         "end": round(len(bed) / TARGET_SR, 3),
                         "caption": cap, "audiocap_id": acid})
    return mixed


def generate_one(args):
    idx, seed, difficulty, bg_type, total_duration, output_dir, split, prefix, naive, mode, target_abs_pos = args
    rng = np.random.RandomState(seed)

    embs      = _resources["audio_embs"]
    meta      = _resources["meta"]
    is_speech = _resources["is_speech"]
    is_ambient= _resources["is_ambient"]
    id2idx    = _resources["id2idx"]
    N         = len(meta)

    sample_id  = f"{prefix}_{idx+1:06d}"
    wav_path   = os.path.join(output_dir, "audio", split, f"{sample_id}.wav")
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)

    is_poly = bool(rng.random() < POLY_RATIO)   # orthogonal: overlap this sample?

    def _sample_gap(rng):
        # poly: force partial overlap (concurrent sounds, onsets still distinct)
        if is_poly:
            return -float(rng.uniform(0.5, 3.0))
        # uniform -5~5s: continuous over overlap(<0) / hard-cut(~0) / silence(>0)
        return float(rng.uniform(-5.0, 5.0))

    try:
        # ── 1. Pick target ────────────────────────────────────────────────
        _ai = _resources.get("allowed_idxs")
        target_idx = int(_ai[rng.randint(0, len(_ai))]) if _ai is not None and len(_ai) else int(rng.randint(0, N))
        t_meta     = meta[target_idx]
        t_emb      = embs[target_idx]
        t_speech   = bool(is_speech[target_idx])

        segs = get_valid_segments(t_meta["audiocap_id"], t_meta["audio_len"])
        seg  = segs[rng.randint(0, len(segs))]
        crop_start, crop_dur = crop_from_segment(seg[0], seg[1], rng, fine=_resources.get("fine_mode", False))

        # ── 2. Compute cosine sim to all clips ────────────────────────────
        t_temb   = _resources["text_embs"][target_idx]
        sim      = embs @ t_emb    # audio sim (N,)
        cap_sim  = _resources["text_embs"] @ t_temb  # caption sim (N,)

        # ── 3. Pick distractors ───────────────────────────────────────────
        # fine mode: more events per second (~1 event per 4s vs 10s)
        per_event_dur = 4 if _resources.get("fine_mode", False) else 10
        n_distractors = max(1, int(total_duration // per_event_dur))

        _amask = _resources.get("allowed_mask")
        if naive:
            candidate_mask = (cap_sim < CAP_SIM_MAX)
            if _amask is not None: candidate_mask &= _amask
            candidate_mask[target_idx] = False
            candidate_idxs = np.where(candidate_mask)[0]
        else:
            lo, hi = SIM_THRESHOLDS[difficulty]
            # cap_sim < CAP_SIM_MAX is a hard constraint — never relaxed
            candidate_mask = (sim >= lo) & (sim < hi) & (cap_sim < CAP_SIM_MAX)
            if _amask is not None: candidate_mask &= _amask
            candidate_mask[target_idx] = False
            candidate_idxs = np.where(candidate_mask)[0]
            if len(candidate_idxs) == 0:
                candidate_mask2 = (sim < hi) & (sim >= 0.0) & (cap_sim < CAP_SIM_MAX)
                if _amask is not None: candidate_mask2 &= _amask
                candidate_mask2[target_idx] = False
                candidate_idxs = np.where(candidate_mask2)[0]

        if len(candidate_idxs) == 0:
            return {"sample_id": sample_id, "success": False, "error": "no valid distractors"}

        chosen = rng.choice(candidate_idxs,
                            size=min(n_distractors, len(candidate_idxs)),
                            replace=False)
        distractor_meta = [meta[i] for i in chosen]
        distractor_sims = [float(sim[i]) for i in chosen]

        # ── 4. Pick background ────────────────────────────────────────────
        bg_clips_audio = []
        bg_actual_type = "none"

        if bg_type != "none":
            ambient_mask = is_ambient.copy()
            ambient_idxs = np.where(ambient_mask)[0]
            bg_sim       = sim[ambient_mask]

            if bg_type == "same_class" and not t_speech:
                bg_cands = ambient_idxs[bg_sim >= BG_SAME_SIM]
            else:
                bg_cands = ambient_idxs[bg_sim < BG_DIFF_SIM]

            if len(bg_cands) >= 1:
                n_bg = ceil(total_duration / 9.5) + 2
                chosen_bg = rng.choice(bg_cands,
                                       size=min(n_bg, len(bg_cands)),
                                       replace=False)
                for bi in chosen_bg:
                    bm = meta[bi]
                    try:
                        a = load_and_resample(bm["audio_path"], 0.0, bm["audio_len"])
                        a = rms_normalize(a, BG_DB)
                        bg_clips_audio.append(a)
                    except Exception:
                        pass
                bg_actual_type = bg_type if not t_speech else "unrelated"

        # ── 5. Load target audio(s) depending on mode ─────────────────────
        t_caption = t_meta["caption"]

        if mode == "long":
            # Merge acoustically similar clips into one long target span
            long_audio, long_dur, long_caption = _build_long_target(target_idx, rng)
            if long_audio is None:
                return {"sample_id": sample_id, "success": False, "error": "long target build failed"}
            t_audios  = [rms_normalize(long_audio, FG_DB)]
            t_caption = long_caption

        elif mode == "repeat" or mode == "repeat_long":
            # Same sound source appears n_repeat times (different crops)
            # repeat: all short crops
            # repeat_long: at least ONE occurrence is long (10-20s), the rest are
            #   normal short crops (NOT all long). long_idx = the guaranteed-long one.
            n_repeat  = rng.randint(2, 4)
            t_audios  = []
            all_segs  = get_valid_segments(t_meta["audiocap_id"], t_meta["audio_len"])
            long_idx  = int(rng.randint(0, n_repeat)) if mode == "repeat_long" else -1
            for j in range(n_repeat):
                r_seg        = all_segs[rng.randint(0, len(all_segs))]
                if mode == "repeat_long" and j == long_idx:
                    # Force long crop: 10-20s, capped by segment length
                    seg_dur = r_seg[1] - r_seg[0]
                    target_cd = float(rng.uniform(10.0, 20.0))
                    r_cd  = min(target_cd, seg_dur)
                    if r_cd < MIN_CROP_SEC:
                        r_cd = seg_dur
                    max_offset = seg_dur - r_cd
                    r_cs = float(r_seg[0]) + float(rng.uniform(0, max(0.0, max_offset)))
                else:
                    r_cs, r_cd   = crop_from_segment(r_seg[0], r_seg[1], rng, fine=_resources.get("fine_mode", False))
                try:
                    ra = load_and_resample(t_meta["audio_path"], r_cs, r_cd)
                    t_audios.append(rms_normalize(ra, FG_DB))
                except Exception:
                    pass
            if not t_audios:
                return {"sample_id": sample_id, "success": False, "error": "repeat target load failed"}

        else:
            # single: one crop of the target
            t_audio  = load_and_resample(t_meta["audio_path"], crop_start, crop_dur)
            t_audios = [rms_normalize(t_audio, FG_DB)]

        # ── 6. Load distractor audios ─────────────────────────────────────
        d_audios = []
        for dm in distractor_meta:
            d_segs = get_valid_segments(dm["audiocap_id"], dm["audio_len"])
            d_seg  = d_segs[rng.randint(0, len(d_segs))]
            d_cs, d_cd = crop_from_segment(d_seg[0], d_seg[1], rng, fine=_resources.get("fine_mode", False))
            try:
                da = load_and_resample(dm["audio_path"], d_cs, d_cd)
                da = rms_normalize(da, FG_DB)
                d_audios.append(da)
            except Exception:
                pass

        if not d_audios:
            return {"sample_id": sample_id, "success": False, "error": "no distractors loaded"}

        # ── 7. Build tagged foreground ─────────────────────────────────────
        # tagged_fg = list of ('t', audio) | ('d', audio)
        # Stratified placement: insert target at the slot whose estimated
        # cumulative start ≈ target_abs_pos (absolute seconds). <0 → random slot.
        tagged_fg = [('d', da) for da in d_audios]
        EST_GAP = 0.3  # avg inter-event gap (s), only for slot-position estimate
        for ta in t_audios:
            if target_abs_pos is not None and target_abs_pos >= 0:
                slot_starts, cum = [0.0], 0.0
                for (_, c) in tagged_fg:
                    cum += len(c) / TARGET_SR + EST_GAP
                    slot_starts.append(cum)
                if len(t_audios) == 1:
                    desired = target_abs_pos
                else:
                    # multi-window: spread occurrences across the timeline
                    desired = rng.uniform(0, max(slot_starts[-1], target_abs_pos))
                tgt_half = (len(ta) / TARGET_SR) / 2.0
                pos = int(np.argmin([abs(s + tgt_half - desired) for s in slot_starts]))
            else:
                pos = int(rng.randint(0, len(tagged_fg) + 1))
            tagged_fg.insert(pos, ('t', ta))

        # Use a write buffer so overlap (gap<0) is a true additive mix.
        # write_pos = end-of-last-written sample; clips are written at
        # clip_start_smp which can be < write_pos for overlap.
        max_samples  = sum(len(c) for _, c in tagged_fg) + int(15 * TARGET_SR)
        fg_buf       = np.zeros(max_samples, dtype=np.float32)
        write_pos    = 0
        target_spans     = []
        distractor_spans = []   # parallel list to distractor_info (insertion order)
        event_layout     = []   # ordered list of {tag, start, end, idx_in_type}

        d_counter = 0
        t_counter = 0
        for i, (tag, clip) in enumerate(tagged_fg):
            clip_start_smp = write_pos

            # Single ±5 gap decides the next clip position: silence(+) / overlap(-) /
            # concat(0). No separate leading gap (avoids double-gap → max silence 5s).
            # First clip clamps to silence-only (nothing before it to overlap) but can
            # still start after 0s, keeping the early-position bias fixed.
            gap_dur = _sample_gap(rng)
            if i == 0:
                gap_dur = max(0.0, gap_dur)
            if gap_dur > 0:
                # Silence: write low-level noise and advance
                sil_n = int(round(gap_dur * TARGET_SR))
                end_s = write_pos + sil_n
                if end_s > len(fg_buf):
                    fg_buf = np.concatenate([fg_buf,
                                             np.zeros(end_s - len(fg_buf), dtype=np.float32)])
                fg_buf[write_pos:end_s] += (rng.randn(sil_n).astype(np.float32) * 0.001)
                write_pos      = end_s
                clip_start_smp = write_pos
            elif gap_dur < 0:
                # True overlap: rewind clip start by ov samples.
                # Both clips play simultaneously — amplitudes add.
                ov             = min(int(abs(gap_dur) * TARGET_SR), len(clip), write_pos)
                clip_start_smp = write_pos - ov
            # gap_dur == 0: hard cut, clip_start_smp stays at write_pos

            end_smp = clip_start_smp + len(clip)
            if end_smp > len(fg_buf):
                fg_buf = np.concatenate([fg_buf,
                                         np.zeros(end_smp - len(fg_buf), dtype=np.float32)])
            fg_buf[clip_start_smp:end_smp] += clip

            span_start = round(clip_start_smp / TARGET_SR, 3)
            span_end   = round(end_smp        / TARGET_SR, 3)
            if tag == 't':
                target_spans.append((span_start, span_end))
                event_layout.append({"tag": "t", "start": span_start, "end": span_end, "idx": t_counter})
                t_counter += 1
            else:
                distractor_spans.append((span_start, span_end))
                event_layout.append({"tag": "d", "start": span_start, "end": span_end, "idx": d_counter})
                d_counter += 1

            write_pos = max(write_pos, end_smp)

        fg_audio = fg_buf[:write_pos]

        # Total-length gate [10, 60]s — same as TAR (unified mechanism). Gap
        # accumulation (silence) can push past 60s, so reject out-of-range builds.
        _actual_dur = len(fg_audio) / TARGET_SR
        if not (10.0 <= _actual_dur <= 60.0):
            return {"sample_id": sample_id, "success": False,
                    "error": f"total_dur {_actual_dur:.1f}s out of [10,60]"}

        # ── 8. Mix background ─────────────────────────────────────────────
        if bg_clips_audio:
            bg_track = crossfade_concat(bg_clips_audio)
            if len(bg_track) < len(fg_audio):
                repeats  = ceil(len(fg_audio) / len(bg_track))
                bg_track = np.tile(bg_track, repeats)
            bg_track = bg_track[:len(fg_audio)]
            t_env    = np.linspace(0, len(bg_track) / TARGET_SR, len(bg_track),
                                   dtype=np.float32)
            period   = float(rng.uniform(8, 15))
            phase    = float(rng.uniform(0, 2 * np.pi))
            envelope = (1.0 + 0.10 * np.sin(2 * np.pi * t_env / period + phase)).astype(np.float32)
            bg_track = bg_track * envelope
            fg_audio = fg_audio + bg_track
            peak = np.abs(fg_audio).max()
            if peak > 0.99:
                fg_audio = fg_audio * (0.99 / peak)

        # ── 8b. Meaningful background bed (poly grounding) ────────────────
        # Lay 1-2 audible meaningful sounds under the audio so the target is
        # grounded amid overlapping background (mutates event_layout with 'b').
        fg_audio = _apply_bed(fg_audio, event_layout, target_idx, rng)

        # ── 9. Save WAV ───────────────────────────────────────────────────
        audio_int16 = (np.clip(fg_audio, -1, 1) * 32767).astype(np.int16)
        wavfile.write(wav_path, TARGET_SR, audio_int16)

        # Single span → scalar; multi-span → list (for repeat mode)
        if len(target_spans) == 1:
            answer_start = target_spans[0][0]
            answer_end   = target_spans[0][1]
        else:
            answer_start = [s for s, _ in target_spans]
            answer_end   = [e for _, e in target_spans]

        return {
            "sample_id":      sample_id,
            "success":        True,
            "audio_path":     wav_path,
            "query":          t_caption,
            "answer_start":   answer_start,
            "answer_end":     answer_end,
            "target_spans":     [list(s) for s in target_spans],
            "distractor_spans": [list(s) for s in distractor_spans],
            "event_layout":     event_layout,
            "total_duration": round(len(fg_audio) / TARGET_SR, 3),
            "mode":           mode,
            "is_poly":        is_poly,
            "difficulty": {
                "level":            "naive" if naive else difficulty,
                "confusability":    round(float(max(distractor_sims)), 3),
                "measured_level":   ("easy" if max(distractor_sims) < 0.30 else
                                     "medium" if max(distractor_sims) < 0.60 else "hard"),
                "distractor_count": len(d_audios),
                "bg_type":          bg_actual_type,
            },
            "target_info": {
                "audiocap_id": t_meta["audiocap_id"],
                "caption":     t_meta["caption"],
                "is_speech":   t_speech,
                "crop_start":  round(crop_start, 3),
                "crop_dur":    round(crop_dur, 3),
            },
            "distractor_info": [
                {
                    "audiocap_id": distractor_meta[j]["audiocap_id"],
                    "caption":     distractor_meta[j]["caption"],
                    "audio_sim":   round(distractor_sims[j], 3),
                }
                for j in range(len(distractor_meta))
            ],
        }

    except Exception as e:
        return {"sample_id": sample_id, "success": False, "error": str(e)}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str,
                        default="/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v3")
    parser.add_argument("--split",     type=str, default="train")
    parser.add_argument("--n_samples", type=int, default=200)
    parser.add_argument("--workers",   type=int, default=16)
    parser.add_argument("--seed",      type=int, default=42)
    parser.add_argument("--prefix",    type=str, default="concat")
    parser.add_argument("--naive",      action="store_true",
                        help="Naive mode: random distractors (no audio_sim filtering), cap_sim<0.5 only")
    parser.add_argument("--val",        action="store_true",
                        help="Use AudioCaps val pool (train/val split separation). Forces BG=none.")
    parser.add_argument("--mode_ratio", type=str, default="single:1.0",
                        help="Mode distribution e.g. 'single:0.6,long:0.2,repeat:0.2'")
    parser.add_argument("--clip_filter", type=str, default=None, choices=[None, "none", "tag", "tar"],
                        help="caption_type source filter: tag=drop sequential+multi_listed, tar=single_pure only")
    parser.add_argument("--difficulty_override", type=str, default=None,
                        choices=[None, "easy", "medium", "hard"],
                        help="Force all samples to a single difficulty (overrides random sampling).")
    parser.add_argument("--bg_type_override", type=str, default=None,
                        choices=[None, "none", "unrelated", "same_class"],
                        help="Force all samples to a single bg_type (overrides random sampling).")
    parser.add_argument("--fine_granularity", action="store_true",
                        help="Use CASTELLA-aligned fine granularity: shorter crops (1-5s biased), more events.")
    parser.add_argument("--duration_min", type=float, default=10.0,
                        help="Minimum total audio duration in seconds (default 10).")
    parser.add_argument("--duration_max", type=float, default=60.0,
                        help="Maximum total audio duration in seconds (default 60).")
    parser.add_argument("--stratify_target", action="store_true",
                        help="Stratified absolute target placement: sample desired abs center "
                             "≈U(0,dmax-pad) first, then set clip duration to cover it, and insert "
                             "the target at the matching timeline slot. Gives ~uniform absolute "
                             "target coverage (fixes early-position bias).")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.output_dir, "audio", args.split), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "metadata"), exist_ok=True)

    rng = np.random.RandomState(args.seed)

    # Parse --mode_ratio
    mode_dist = {}
    for part in args.mode_ratio.split(","):
        m, p = part.strip().split(":")
        mode_dist[m.strip()] = float(p.strip())
    mode_names = list(mode_dist.keys())
    mode_probs = np.array([mode_dist[m] for m in mode_names], dtype=float)
    mode_probs /= mode_probs.sum()

    # Sample per-item parameters
    if args.difficulty_override:
        # Force all samples to a specific difficulty (e.g., "easy", "medium", "hard")
        difficulties = np.array([args.difficulty_override] * args.n_samples)
    elif args.val:
        # Exact equal split per difficulty tier
        per_tier = args.n_samples // 3
        remainder = args.n_samples - per_tier * 3
        difficulties = np.array(
            ["easy"] * per_tier + ["medium"] * per_tier + ["hard"] * (per_tier + remainder)
        )
        rng.shuffle(difficulties)
    else:
        # TAG/TAR UNIFIED: foreground distractors = EASY only (low audio-sim, <0.30).
        # No medium/hard mixing — matches TAR's AUDIO_SIM_MAX=0.30.
        difficulties = np.array(["easy"] * args.n_samples)
    # Val: BG=none (val pool is small, no ambient subset)
    if args.val:
        bg_types = np.full(args.n_samples, "none")
    elif args.bg_type_override is not None:
        bg_types = np.full(args.n_samples, args.bg_type_override)
    else:
        # TAG/TAR UNIFIED: background = ambient UNRELATED only (no 'none'/'same_class').
        # Matches TAR's _pick_bg (ambient clips, bg_sim<0.20).
        bg_types = np.full(args.n_samples, "unrelated")
    seeds        = rng.randint(0, 2**31, size=args.n_samples)
    modes        = rng.choice(mode_names, size=args.n_samples, p=mode_probs)
    # Stratified absolute target placement: sample desired abs center first
    # (≈U(0,dmax-pad)), then set clip duration to cover it → ~uniform abs coverage.
    if args.stratify_target:
        pad = 5.0
        target_abs = rng.uniform(0.0, max(args.duration_min, args.duration_max - pad), size=args.n_samples)
        base_dur   = rng.uniform(args.duration_min, args.duration_max, size=args.n_samples)
        durations  = np.clip(np.maximum(target_abs + pad, base_dur), args.duration_min, args.duration_max)
    else:
        durations  = rng.uniform(args.duration_min, args.duration_max, size=args.n_samples)
        target_abs = np.full(args.n_samples, -1.0)

    worker_args = [
        (i, int(seeds[i]), difficulties[i], bg_types[i],
         float(durations[i]), args.output_dir, args.split, args.prefix, args.naive, modes[i],
         float(target_abs[i]))
        for i in range(args.n_samples)
    ]

    embs_dir  = VAL_EMBS_DIR  if args.val else EMBS_DIR
    seg_cache = VAL_SEG_CACHE if args.val else SEG_CACHE
    ann_json  = VAL_ANN_JSON  if args.val else TRAIN_JSON

    print(f"Generating {args.n_samples} samples with {args.workers} workers...")
    if args.val:
        print("  [VAL mode] Using AudioCaps val pool, BG=none")
    results = []
    with mp.Pool(
        processes=args.workers,
        initializer=init_worker,
        initargs=(embs_dir, seg_cache, ann_json, args.val, args.fine_granularity, args.clip_filter),
    ) as pool:
        for r in tqdm(pool.imap(generate_one, worker_args, chunksize=4),
                      total=args.n_samples):
            results.append(r)

    # Save metadata
    successes = [r for r in results if r["success"]]
    failures  = [r for r in results if not r["success"]]
    print(f"\nSuccess: {len(successes)}, Failed: {len(failures)}")
    if failures[:3]:
        for f in failures[:3]:
            print(f"  FAIL: {f['sample_id']} — {f['error']}")

    meta_path = os.path.join(args.output_dir, "metadata", f"{args.split}_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(successes, f, indent=2, ensure_ascii=False)
    print(f"Saved → {meta_path}")

    # Stats
    durs  = [r["total_duration"] for r in successes]
    bgs   = [r["difficulty"]["bg_type"] for r in successes]
    confs = [r["difficulty"]["confusability"] for r in successes]
    from collections import Counter
    print(f"\nDuration:        min={min(durs):.1f}s  max={max(durs):.1f}s  mean={np.mean(durs):.1f}s")
    print(f"BG type:         {dict(Counter(bgs))}")
    print(f"Confusability:   mean={np.mean(confs):.3f}  max={max(confs):.3f}")
    if not args.naive:
        diffs = [r["difficulty"]["level"] for r in successes]
        print(f"Difficulty:      {dict(Counter(diffs))}")
    mode_counts = [r.get("mode", "single") for r in successes]
    print(f"Mode:            {dict(Counter(mode_counts))}")
    multi_span  = sum(1 for r in successes if isinstance(r["answer_start"], list))
    print(f"Multi-span:      {multi_span} / {len(successes)}")


if __name__ == "__main__":
    main()
