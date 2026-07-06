#!/usr/bin/env python3
"""
Reasoning dataset builder — 4 sub-tasks (Ordering, N-th, Counting, Duration).
All outputs are span(s) — grounded temporal retrieval.

Audio compositions:
  Type A (single-moment-per-class): 2-6 different events, each 1 instance
    → used for Ordering, Duration
  Type B (multi-instance-same-class): target class 1-6 instances + 1-2 distractor classes
    → used for N-th, Counting

Usage:
    python build_reasoning_concat.py \
        --output_dir AudioCapsConcat_reasoning_v1 \
        --n_samples 5000 \
        --workers 32
"""
import argparse, json, os, random, re
import multiprocessing as mp
from pathlib import Path
from math import ceil

import numpy as np
import scipy.io.wavfile as wavfile

# Import helpers from existing build script
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_audiocaps_concat import (
    load_and_resample, rms_normalize, crossfade_concat,
    get_valid_segments, crop_from_segment,
    init_worker,
    TARGET_SR, FG_DB, BG_DB, MIN_CROP_SEC,
    EMBS_DIR, SEG_CACHE, TRAIN_JSON,
    _resources,
)

# ── Reasoning config ─────────────────────────────────────────────────────────
CAP_SIM_MAX_DISTR = 0.50    # distractor caption similarity upper bound
AUDIO_SIM_MAX     = 0.30    # easy distractor (audio_sim < 0.30)
SAME_CLASS_TEXT_SIM_MIN = 0.65  # multi-instance same-class threshold (text-emb cosine)
AUDIO_SIM_MIN           = 0.70  # AND require clip(audio-emb) cosine >= this (sounds alike, not just worded alike)

SHORT_CROP_RANGE = (2.0, 6.0)     # short instance crop range (TREA-style short events)
LONG_CROP_RANGE  = (6.0, 15.0)    # long instance crop range
# Fine granularity overrides (CASTELLA-aligned):
SHORT_CROP_RANGE_FINE = (1.0, 3.5)
LONG_CROP_RANGE_FINE  = (3.5, 7.0)
TOTAL_DURATION_MIN_FINE = 8.0
TOTAL_DURATION_MAX_FINE = 25.0
DURATION_VARIED_RANGE = (1.5, 15.0)  # for Duration sub-task — high variance

TOTAL_DURATION_MIN = 10.0
TOTAL_DURATION_MAX = 60.0
AVG_GAP_SEC = 0.3                 # avg gap (0.3-2s 50%, 0 20%, -2-0 30%) → ~0.3s
MIN_PER_EVENT_DUR = 1.0           # minimum crop per event

# Sub-task distribution — 5-way uniform (added 'presence' for negative/absence
# calibration; fixes yes-bias hallucination on "is X present?" questions).
SUBTASK_DIST = {
    "ordering": 0.20,
    "nth":      0.20,
    "counting": 0.20,
    "duration": 0.20,
    "presence": 0.20,
}
# Within presence: fraction of NEGATIVE (queried sound absent → "not present").
PRESENCE_NEG_RATIO = 0.5

# Short/long ratio per sub-task (except duration which is inherent variation)
SHORT_LONG_RATIO = 0.5   # 50% short, 50% long (raise long to fill longer durations)

# ── Meaningful ambient bed (nested polyphony) ────────────────────────────────
# A MEANINGFUL continuous sound (engine hum, rain, water, wind, crowd, machine,
# music, ...) laid UNDER the foreground as a labeled, concurrent event with its
# TRUE span. Unlike the faint unrelated bg (_pick_bg, -35dB, never labeled), the
# bed is clearly audible (BED_DB) and written into event_layout, so the model
# learns "an audible sustained sound plays over [its span] while transient events
# occur on top" — general polyphony, NOT music-specific, NOT always full-span.
#
# Two side-effects we explicitly avoid:
#   1) "ambient => always longest": bed span is VARIABLE (sometimes fully wraps,
#      sometimes only part), so duration's answer is sometimes the bed, sometimes
#      a long foreground event.
#   2) over-detection of faint noise: faint bg stays a separate UNLABELED tier.
BED_PROB     = float(os.environ.get("BED_PROB", "0.15"))  # poly rate = AudioCaps meaningful-simultaneous (~15%)
BED_DB       = -26.0   # bed RMS (audible: above faint bg -35, below FG -20)
BED_MIN_SEC  = 6.0     # bed must be a real sustained sound, not a blip
# Meaningful continuous-sound categories (applied to ambient captions). General,
# NOT music-biased — music is just one of many.
_MEANINGFUL_AMBIENT_RE = re.compile(
    r"\b(rain|wind|water|stream|river|ocean|wave|engine|motor|machine|mechan|traffic"
    r"|hum|buzz|drone|fan|whir|idl|fire|crackl|sizzl|boil|shower|crowd|chatter|murmur"
    r"|applause|cheer|music|song|melod|guitar|piano|drum|violin|orchestr|insect|cricket"
    r"|bird|wave|surf|waterfall|helicopter|aircraft|airplane|propeller|train)\b", re.I)


# ── Helpers ──────────────────────────────────────────────────────────────────

# Orthogonal polyphony: fraction of samples whose foreground events OVERLAP
# concurrently (partial overlap → multiple sounds at once, distinct onsets kept)
# instead of the default sequential placement. Applied across ALL subtasks
# (realism: real audio overlaps), targets the MMAU overlap/counting gap.
POLY_RATIO = float(os.environ.get("POLY_RATIO", "0"))


def _sample_gap(rng, poly=False):
    # poly: force partial overlap (concurrent sounds, onsets still distinct)
    if poly:
        return -float(rng.uniform(0.5, 3.0))
    # uniform -5~5s: continuous over overlap(<0) / hard-cut(~0) / silence(>0)
    return float(rng.uniform(-5.0, 5.0))


def _pick_crop(audiocap_id: int, audio_len: float, mode: str, rng,
               override_target_dur: float = None) -> tuple:
    """Pick (crop_start, crop_dur) within a valid segment.

    mode: 'short' (2-6s), 'long' (6-15s), 'varied' (1.5-15s)
    override_target_dur: if set, use this as the target crop duration (overrides mode range)
    """
    segs = get_valid_segments(audiocap_id, audio_len)
    seg  = segs[rng.randint(0, len(segs))]
    seg_dur = seg[1] - seg[0]

    if override_target_dur is not None:
        target_dur = float(override_target_dur)
    else:
        if mode == "short":
            lo, hi = SHORT_CROP_RANGE
        elif mode == "long":
            lo, hi = LONG_CROP_RANGE
        elif mode == "varied":
            lo, hi = DURATION_VARIED_RANGE
        else:
            lo, hi = SHORT_CROP_RANGE
        target_dur = float(rng.uniform(lo, hi))

    crop_dur = max(MIN_CROP_SEC, min(target_dur, seg_dur))
    max_offset = seg_dur - crop_dur
    crop_start = float(seg[0]) + float(rng.uniform(0, max(0.0, max_offset)))
    return crop_start, crop_dur


def _iterative_crop_budget(target_total_dur, n_events, mode, rng):
    """Iteratively compute per-event crop duration, adjusting remaining budget each step.

    Returns list of n_events crop durations, each in valid range for mode.
    Each subsequent crop's target uses (remaining_budget / remaining_events) so
    that final sum is closer to target_total_dur.
    """
    gap_total = AVG_GAP_SEC * max(0, n_events - 1)
    crop_budget = target_total_dur - gap_total
    if crop_budget < n_events * MIN_PER_EVENT_DUR:
        return None

    if mode == "varied":
        lo, hi = DURATION_VARIED_RANGE  # (1.5, 15.0) — wide
    elif mode == "long":
        lo, hi = LONG_CROP_RANGE
    else:
        lo, hi = SHORT_CROP_RANGE

    durs = []
    remaining_budget = crop_budget
    remaining_events = n_events
    for _ in range(n_events):
        per_event = remaining_budget / remaining_events
        if mode == "varied":
            # Wide variance: ±50% of per_event
            d = per_event * float(rng.uniform(0.5, 1.5))
        else:
            # ±25% variance
            d = per_event * float(rng.uniform(0.75, 1.25))
        # Clamp to mode range AND ensure we leave enough for remaining events
        max_takeable = remaining_budget - MIN_PER_EVENT_DUR * (remaining_events - 1)
        d = max(MIN_PER_EVENT_DUR, min(hi, d, max_takeable))
        d = max(lo, d) if d >= lo else lo  # at least lo
        d = min(d, max_takeable, hi)
        durs.append(d)
        remaining_budget -= d
        remaining_events -= 1
        if remaining_budget < 0:
            remaining_budget = 0
    return durs


# Keep alias for backward compatibility (gen_type_A/B use this name)
_budget_event_durations = _iterative_crop_budget


def _pick_n_events_for_duration(target_total_dur, mode, rng):
    """Decide n_events based on target_total_dur and crop mode."""
    if mode == "long":
        # Long crops 6-15s: fewer events per duration
        if target_total_dur < 15: return 2
        elif target_total_dur < 30: return rng.randint(2, 4)
        elif target_total_dur < 45: return rng.randint(3, 5)
        else: return rng.randint(4, 6)
    else:
        # Short or varied: more events possible
        if target_total_dur < 15: return rng.randint(2, 4)
        elif target_total_dur < 30: return rng.randint(2, 5)
        elif target_total_dur < 45: return rng.randint(3, 6)
        else: return rng.randint(3, 6)


def _build_audio(audio_clips, total_target_dur, rng, poly=False):
    """Concat audio_clips with random gaps. Returns (fg_buf, event_layout) where
    event_layout = list of (start_sec, end_sec, idx_in_input).
    poly=True → events overlap concurrently (partial overlap)."""
    # +5s per clip headroom for the ±5 silence gaps (plus a 20s safety margin).
    max_samples = sum(len(c) for c in audio_clips) + int((20 + 5 * len(audio_clips)) * TARGET_SR)
    fg_buf = np.zeros(max_samples, dtype=np.float32)
    write_pos = 0
    layout = []

    for i, clip in enumerate(audio_clips):
        clip_start = write_pos
        # Single ±5 gap decides the next clip position: silence(+) / overlap(-) /
        # concat(0). No separate leading gap (avoids double-gap → max silence stays 5s).
        # First clip clamps to silence-only (nothing before it to overlap) but can
        # still start after 0s, which keeps the early-position bias fixed.
        gap = _sample_gap(rng, poly=poly)
        if i == 0:
            gap = max(0.0, gap)
        if gap > 0:
            sil_n = int(round(gap * TARGET_SR))
            fg_buf[write_pos:write_pos+sil_n] += (rng.randn(sil_n).astype(np.float32) * 0.001)
            write_pos += sil_n
            clip_start = write_pos
        elif gap < 0:
            ov = min(int(abs(gap) * TARGET_SR), len(clip), write_pos)
            clip_start = write_pos - ov
        end_smp = clip_start + len(clip)
        if end_smp > len(fg_buf):
            fg_buf = np.concatenate([fg_buf, np.zeros(end_smp - len(fg_buf), dtype=np.float32)])
        fg_buf[clip_start:end_smp] += clip
        layout.append((round(clip_start / TARGET_SR, 3),
                       round(end_smp / TARGET_SR, 3),
                       i))
        write_pos = max(write_pos, end_smp)

    return fg_buf[:write_pos], layout


def _mix_bg(fg_audio, bg_clips_audio, rng):
    """Mix unrelated bg track onto fg_audio."""
    if not bg_clips_audio:
        return fg_audio
    bg_track = crossfade_concat(bg_clips_audio)
    if len(bg_track) < len(fg_audio):
        repeats = ceil(len(fg_audio) / len(bg_track))
        bg_track = np.tile(bg_track, repeats)
    bg_track = bg_track[:len(fg_audio)]
    t_env = np.linspace(0, len(bg_track) / TARGET_SR, len(bg_track), dtype=np.float32)
    period = float(rng.uniform(8, 15))
    phase = float(rng.uniform(0, 2 * np.pi))
    envelope = (1.0 + 0.10 * np.sin(2 * np.pi * t_env / period + phase)).astype(np.float32)
    bg_track = bg_track * envelope
    mixed = fg_audio + bg_track
    peak = np.abs(mixed).max()
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed


def _pick_bg(target_idx, rng, total_dur):
    """Pick 'unrelated' ambient bg clips."""
    is_ambient = _resources["is_ambient"]
    embs       = _resources["audio_embs"]
    meta       = _resources["meta"]

    t_emb = embs[target_idx]
    sim   = embs @ t_emb

    ambient_idxs = np.where(is_ambient)[0]
    bg_sim       = sim[ambient_idxs]
    bg_cands     = ambient_idxs[bg_sim < 0.20]  # unrelated only

    if len(bg_cands) == 0:
        return []
    n_bg = ceil(total_dur / 9.5) + 2
    chosen = rng.choice(bg_cands, size=min(n_bg, len(bg_cands)), replace=False)
    bg_audios = []
    for bi in chosen:
        bm = meta[bi]
        try:
            a = load_and_resample(bm["audio_path"], 0.0, bm["audio_len"])
            a = rms_normalize(a, BG_DB)
            bg_audios.append(a)
        except Exception:
            pass
    return bg_audios


def _pick_distinct_classes(target_idx, n_classes, rng):
    """Pick n_classes different events with caption_sim<0.5 to target.
    Returns list of indices."""
    embs       = _resources["audio_embs"]
    text_embs  = _resources["text_embs"]
    is_speech  = _resources["is_speech"]
    is_ambient = _resources["is_ambient"]
    N = len(_resources["meta"])

    t_emb  = embs[target_idx]
    t_temb = text_embs[target_idx]
    sim     = embs @ t_emb
    cap_sim = text_embs @ t_temb

    # Candidates: non-speech, non-ambient, low caption sim (different class), easy audio sim
    candidate_mask = (
        (cap_sim < CAP_SIM_MAX_DISTR) &
        (sim < AUDIO_SIM_MAX) &
        ~is_speech &
        ~is_ambient
    )
    _amask = _resources.get("allowed_mask")
    if _amask is not None: candidate_mask &= _amask
    candidate_mask[target_idx] = False
    cands = np.where(candidate_mask)[0]
    if len(cands) < n_classes:
        return None
    chosen = rng.choice(cands, size=n_classes, replace=False)
    return list(chosen)


def _pick_same_class_instances(target_idx, n_instances, rng):
    """v3 style: a multi-instance target = the SAME CLASS appearing several times via
    DIFFERENT recordings (similar but distinct clips), NOT the same clip repeated.
    Same-clip repetition trained a degenerate 'repeat the same segment' habit that broke
    counting; different recordings avoid that. distinct is counted by GROUP (the target
    class = 1) in reannotate, not by audiocap_id.

    'Same class' requires BOTH caption(text-emb) similarity AND clip(audio-emb)
    similarity >= AUDIO_SIM_MIN — caption wording alone is unreliable (similar words
    can sound different), so the audio-emb gate confirms they actually SOUND alike."""
    text_embs  = _resources["text_embs"]
    audio_embs = _resources["audio_embs"]
    is_speech  = _resources["is_speech"]
    is_ambient = _resources["is_ambient"]
    cap_sim = text_embs @ text_embs[target_idx]
    aud_sim = audio_embs @ audio_embs[target_idx]
    n_extra = n_instances - 1
    # graded fallback: (text, audio) thresholds loosen if the strict pool is too small
    for t_thr, a_thr in [(SAME_CLASS_TEXT_SIM_MIN, AUDIO_SIM_MIN), (0.55, 0.6), (0.55, 0.5)]:
        same_mask = (cap_sim >= t_thr) & (cap_sim < 0.99) & (aud_sim >= a_thr)
        same_mask[target_idx] = False
        same_mask &= ~is_speech & ~is_ambient
        _amask = _resources.get("allowed_mask")
        if _amask is not None: same_mask &= _amask
        cands = np.where(same_mask)[0]
        if len(cands) >= n_extra:
            break
    else:
        return None
    extra = rng.choice(cands, size=n_extra, replace=False)
    return [target_idx] + list(extra)


def _meaningful_ambient_idxs():
    """Lazily compute+cache the meaningful-ambient index pool: is_ambient AND a
    recognizable continuous-sound caption (rain/engine/water/crowd/...)."""
    cached = _resources.get("meaningful_ambient_idxs")
    if cached is not None:
        return cached
    is_ambient = _resources["is_ambient"]
    meta       = _resources["meta"]
    idxs = np.array([i for i in np.where(is_ambient)[0]
                     if _MEANINGFUL_AMBIENT_RE.search(meta[int(i)].get("caption", ""))],
                    dtype=np.int64)
    _resources["meaningful_ambient_idxs"] = idxs
    return idxs


def _pick_meaningful_ambient(target_idx, rng):
    """Pick a meaningful-ambient seed clip UNRELATED to the target (so the bed is a
    different sound, not the queried one). Returns meta idx or None."""
    pool = _meaningful_ambient_idxs()
    if len(pool) == 0:
        return None
    embs = _resources["audio_embs"]
    sim  = embs[pool] @ embs[target_idx]
    cand = pool[(sim < 0.35)]            # unrelated to target class
    if len(cand) == 0:
        return None
    return int(cand[rng.randint(0, len(cand))])


def _pick_similar_meaningful(seed_idx, target_idx, rng):
    """For a multi-sound background: pick a DIFFERENT recording that is SIMILAR to
    `seed_idx` (audio-emb sim >= AUDIO_SIM_MIN) — 'different but similar' — and still
    unrelated to the target. Returns meta idx or None (caller falls back to random)."""
    pool = _meaningful_ambient_idxs()
    if len(pool) == 0:
        return None
    embs = _resources["audio_embs"]
    sim_seed = embs[pool] @ embs[seed_idx]
    sim_tgt  = embs[pool] @ embs[target_idx]
    cand = pool[(sim_seed >= AUDIO_SIM_MIN) & (sim_seed < 0.99) & (sim_tgt < 0.35)]
    cand = cand[cand != seed_idx]
    if len(cand) == 0:
        return None
    return int(cand[rng.randint(0, len(cand))])


def _one_bed_component(seed_idx, target_len, rng):
    """One coherent background sound: take a RANDOM crop (>=6s, 'long' mode) of the
    seed clip — not always from the start — then loop/truncate to target_len and
    normalize to BED_DB. Kept as a SINGLE sound (accurate label). Returns
    (audio, caption, audiocap_id) or None."""
    m = _resources["meta"][seed_idx]
    cs, cd = _pick_crop(m["audiocap_id"], m["audio_len"], "long", rng)  # 'long' => >=6s random crop
    try:
        a = load_and_resample(m["audio_path"], cs, cd)
    except Exception:
        return None
    if a is None or len(a) == 0:
        return None
    if len(a) < target_len:
        a = np.tile(a, ceil(target_len / len(a)))   # loop the cropped segment to fill the span
    a = rms_normalize(a[:target_len], BED_DB)
    return a, m["caption"], m["audiocap_id"]


def _apply_bed(fg_audio, clips, layout, target_idx, rng):
    """With prob BED_PROB, lay 1-2 meaningful background sounds UNDER fg_audio.
    Each is a RANDOM meaningful sound (any class, unrelated to target — NOT
    same-class), placed at a VARIABLE span (40% fully wrap, else partial), mixed
    and labeled as a 'background' event with its TRUE span. So the background is a
    RANDOM mix of different meaningful sounds, not one coherent same-class bed.
    (The 'meaningless ambient' half is the always-on faint bg in _pick_bg; the
    'no meaningful background' half is the 1-BED_PROB samples.)
    All 'background' events are excluded from distinct count (reannotate)."""
    if rng.random() >= BED_PROB:
        return fg_audio
    total = len(fg_audio)
    seed_idx = _pick_meaningful_ambient(target_idx, rng)   # one meaningful continuous sound, != target
    if seed_idx is None:
        return fg_audio
    # additive, FULL-SPAN (0~total): a real continuous background plays throughout,
    # so it is genuinely the longest event — that's reality, not a benchmark shortcut.
    built = _one_bed_component(seed_idx, total, rng)
    if built is None:
        return fg_audio
    bed, caption, acid = built
    mixed = fg_audio.copy()
    mixed[:len(bed)] += bed[:total]
    peak = np.abs(mixed).max()
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    clips.append({
        "audiocap_id": acid, "caption": caption,
        "audio": bed, "crop_start": 0.0, "crop_dur": round(len(bed) / TARGET_SR, 3),
        "event_class": "background", "is_target": False,
    })
    layout.append((0.0, round(len(bed) / TARGET_SR, 3), len(clips) - 1))
    return mixed


# ── Sub-task generators ──────────────────────────────────────────────────────

def gen_type_A(target_idx, n_events, crop_mode, rng, target_total_dur=None):
    """Type A composition: n_events different event classes, each 1 instance.
    crop_mode: 'short', 'long', 'varied'
    target_total_dur: if set, budget per-event crops to hit total.
    Returns: list of clip dicts ordered by appearance.
    """
    meta = _resources["meta"]
    # Pick n_events-1 distinct classes (target is 1st)
    other_idxs = _pick_distinct_classes(target_idx, n_events - 1, rng)
    if other_idxs is None:
        return None

    all_idxs = [target_idx] + list(other_idxs)
    rng.shuffle(all_idxs)  # random order

    # Budget durations to fit total_target_dur if given
    if target_total_dur is not None:
        durs = _budget_event_durations(target_total_dur, n_events, crop_mode, rng)
        if durs is None:
            return None
    else:
        durs = [None] * n_events

    clips = []
    for ai, dur in zip(all_idxs, durs):
        m = meta[ai]
        cs, cd = _pick_crop(m["audiocap_id"], m["audio_len"], crop_mode, rng, override_target_dur=dur)
        try:
            a = load_and_resample(m["audio_path"], cs, cd)
            a = rms_normalize(a, FG_DB)
        except Exception:
            return None
        clips.append({
            "audiocap_id": m["audiocap_id"],
            "caption": m["caption"],
            "audio": a,
            "crop_start": cs,
            "crop_dur": cd,
            "is_target": (ai == target_idx),
            "event_class": "target" if (ai == target_idx) else "distractor",
        })
    return clips


def gen_type_B(target_idx, n_instances, n_distractor_classes, crop_mode, rng, target_total_dur=None):
    """Type B composition: target class appears n_instances times + distractor classes.
    target_total_dur: if set, budget per-event crops to hit total.
    Returns: list of clip dicts with 'event_class' = 'target' or 'distractor'.
    """
    meta = _resources["meta"]
    same_class_idxs = _pick_same_class_instances(target_idx, n_instances, rng)
    if same_class_idxs is None:
        return None
    distr_idxs = _pick_distinct_classes(target_idx, n_distractor_classes, rng) if n_distractor_classes > 0 else []
    if distr_idxs is None:
        distr_idxs = []

    total_n = len(same_class_idxs) + len(distr_idxs)
    if target_total_dur is not None:
        durs = _budget_event_durations(target_total_dur, total_n, crop_mode, rng)
        if durs is None:
            return None
    else:
        durs = [None] * total_n

    clips = []
    di = 0
    for ai in same_class_idxs:
        m = meta[ai]
        cs, cd = _pick_crop(m["audiocap_id"], m["audio_len"], crop_mode, rng, override_target_dur=durs[di])
        di += 1
        try:
            a = load_and_resample(m["audio_path"], cs, cd)
            a = rms_normalize(a, FG_DB)
        except Exception:
            return None
        clips.append({
            "audiocap_id": m["audiocap_id"], "caption": m["caption"], "audio": a,
            "crop_start": cs, "crop_dur": cd, "event_class": "target",
        })
    for ai in distr_idxs:
        m = meta[ai]
        cs, cd = _pick_crop(m["audiocap_id"], m["audio_len"], crop_mode, rng, override_target_dur=durs[di])
        di += 1
        try:
            a = load_and_resample(m["audio_path"], cs, cd)
            a = rms_normalize(a, FG_DB)
        except Exception:
            continue
        clips.append({
            "audiocap_id": m["audiocap_id"], "caption": m["caption"], "audio": a,
            "crop_start": cs, "crop_dur": cd, "event_class": "distractor",
        })
    rng.shuffle(clips)
    return clips


# ── Query/think/answer generators ────────────────────────────────────────────

def _fmt_span(s, e):
    return f"{s:.3f} to {e:.3f}"


_CONNECTOR_WORDS = {"and", "or", "but", "with", "while", "as", "then", "the", "a", "an",
                    "of", "in", "on", "at", "for", "to", "from", "by", "is", "are", "was"}

def _fmt_short_cap(c, n=8):
    """Use full caption (strip trailing dot). Truncation removed —
    short cap was cutting at connectors like 'and', 'while' midsentence."""
    words = c.strip().rstrip('.').split()
    # Cap at ~14 words max as safety, but most captions are <12 words
    if len(words) > 14:
        words = words[:14]
        # Strip trailing connector
        while words and words[-1].lower() in _CONNECTOR_WORDS:
            words.pop()
    return ' '.join(words)


def gen_query_ordering(clips, layout, rng):
    """Ordering: timeline + 1-line rule-based reasoning."""
    sorted_events = sorted(layout, key=lambda x: x[0])
    # A sustained background layer is concurrent (full-span), so 'immediately
    # before/after' is meaningless for it — exclude it from ref/target selection,
    # but keep it in the displayed timeline.
    fg_events = [ev for ev in sorted_events
                 if clips[ev[2]].get("event_class") != "background"]
    n = len(fg_events)
    if n < 2:
        return None

    direction = rng.choice(["before", "after"])
    if direction == "before":
        ref_pos = rng.randint(1, n)
    else:
        ref_pos = rng.randint(0, n - 1)
    ref_s, ref_e, ref_idx = fg_events[ref_pos]
    ref_caption = clips[ref_idx]["caption"]

    if direction == "before":
        tgt_s, tgt_e, tgt_idx = fg_events[ref_pos - 1]
        rel_word = "IMMEDIATELY BEFORE"
        rel_short = "immediately before"
    else:
        tgt_s, tgt_e, tgt_idx = fg_events[ref_pos + 1]
        rel_word = "IMMEDIATELY AFTER"
        rel_short = "immediately after"

    short_ref = _fmt_short_cap(ref_caption, n=8)
    short_tgt = _fmt_short_cap(clips[tgt_idx]["caption"], n=8)

    Q = f"Locate the event that occurs {rel_word} '{short_ref}'."

    # Timeline + 1-line reasoning
    tl_lines = []
    for s, e, i in sorted_events:
        c = _fmt_short_cap(clips[i]["caption"], n=6)
        tl_lines.append(f'{s:.2f}-{e:.2f}s: {c}.')
    timeline = " ".join(tl_lines)

    think = f'<think>\n{timeline}\n</think>'
    answer = f"<answer>{_fmt_span(tgt_s, tgt_e)}</answer>"
    return Q, think, answer, (tgt_s, tgt_e)


def gen_query_nth(clips, layout, rng):
    """N-th: timeline (all events) + 1-line reasoning."""
    # Full timeline (target + distractor)
    sorted_all = sorted(layout, key=lambda x: x[0])
    target_events = [(s, e, i) for s, e, i in sorted_all if clips[i]["event_class"] == "target"]
    n = len(target_events)
    if n < 1:
        return None

    # Uniform over target positions 1..min(n,5) so the queried ordinal is
    # balanced, not biased toward early positions (first/second). 'last' is used
    # as the label half the time when the final position happens to be chosen.
    ordinals = ["first", "second", "third", "fourth", "fifth"]
    max_pos = min(n, len(ordinals))
    idx_pos = int(rng.randint(0, max_pos))      # 0..max_pos-1 uniform
    if idx_pos == n - 1 and rng.random() < 0.5:
        pos = "last"
    else:
        pos = ordinals[idx_pos]

    tgt_s, tgt_e, tgt_idx = target_events[idx_pos]
    tgt_cap_short = _fmt_short_cap(clips[tgt_idx]["caption"], n=6)

    Q = f"Locate the {pos.upper()} occurrence of '{tgt_cap_short}'."

    # Timeline (all events) + reasoning conclusion
    tl_lines = []
    for s, e, i in sorted_all:
        c = _fmt_short_cap(clips[i]["caption"], n=6)
        tl_lines.append(f'{s:.2f}-{e:.2f}s: {c}.')
    timeline = " ".join(tl_lines)

    think = f'<think>\n{timeline}\n</think>'
    answer = f"<answer>{_fmt_span(tgt_s, tgt_e)}</answer>"
    return Q, think, answer, (tgt_s, tgt_e)


def gen_query_counting(clips, layout, rng):
    """Counting: timeline (all events) + 1-line reasoning."""
    sorted_all = sorted(layout, key=lambda x: x[0])
    target_events = [(s, e, i) for s, e, i in sorted_all if clips[i]["event_class"] == "target"]
    n = len(target_events)
    if n < 1:
        return None

    tgt_idx = target_events[0][2]
    tgt_cap_short = _fmt_short_cap(clips[tgt_idx]["caption"], n=6)

    Q = f"Locate ALL occurrences of '{tgt_cap_short}' in the audio."

    tl_lines = []
    for s, e, i in sorted_all:
        c = _fmt_short_cap(clips[i]["caption"], n=6)
        tl_lines.append(f'{s:.2f}-{e:.2f}s: {c}.')
    timeline = " ".join(tl_lines)

    think = f'<think>\n{timeline}\n</think>'
    span_strs = [_fmt_span(s, e) for s, e, _ in target_events]
    answer = f"<answer>{', '.join(span_strs)}</answer>"
    return Q, think, answer, [(s, e) for s, e, _ in target_events]


def gen_query_duration(clips, layout, rng):
    """Ask longest/shortest event."""
    if len(layout) < 2:
        return None
    # Compute durations
    by_dur = sorted(layout, key=lambda x: (x[1] - x[0]))
    direction = rng.choice(["longest", "shortest"])
    if direction == "longest":
        tgt_s, tgt_e, tgt_idx = by_dur[-1]
    else:
        tgt_s, tgt_e, tgt_idx = by_dur[0]

    Q = f"Locate the {direction.upper()} event in the audio."

    # Timeline (timestamp + caption only; no duration annotation)
    sorted_by_time = sorted(layout, key=lambda x: x[0])
    tl_lines = []
    for s, e, i in sorted_by_time:
        c = _fmt_short_cap(clips[i]["caption"], n=6)
        tl_lines.append(f'{s:.2f}-{e:.2f}s: {c}.')
    timeline = " ".join(tl_lines)

    think = f'<think>\n{timeline}\n</think>'
    answer = f"<answer>{_fmt_span(tgt_s, tgt_e)}</answer>"
    return Q, think, answer, (tgt_s, tgt_e)


def gen_query_presence(clips, layout, rng, is_present, target_idx):
    """Presence/absence: "is sound X present?" — Yes (with ordinal position) or
    No (not present). NEGATIVE case queries a hard-negative class that is NOT in
    the audio (timeline honestly excludes it → trains the model to say "no" instead
    of hallucinating the queried sound). Returns 5-tuple with extra presence info.
    """
    sorted_events = sorted(layout, key=lambda x: x[0])
    fg = [ev for ev in sorted_events
          if clips[ev[2]].get("event_class") != "background"]
    if len(fg) < 1:
        return None

    tl_lines = [f'{s:.2f}-{e:.2f}s: {_fmt_short_cap(clips[i]["caption"], n=6)}.'
                for s, e, i in sorted_events]
    think = f'<think>\n{" ".join(tl_lines)}\n</think>'

    # unique foreground captions in order of appearance
    present_caps = []
    for s, e, i in fg:
        c = clips[i]["caption"]
        if c not in present_caps:
            present_caps.append(c)

    if is_present:
        qpos = int(rng.randint(0, len(present_caps)))
        query_caption = present_caps[qpos]
        position = qpos            # 0-based ordinal among unique fg events
        ans_txt = "Yes"
    else:
        # hard-negative: a real sound class NOT present in this audio
        absent_idxs = _pick_distinct_classes(target_idx, 6, rng)
        if absent_idxs is None:
            return None
        meta = _resources["meta"]
        in_caps = {clips[i]["caption"] for _, _, i in sorted_events}
        cand = [ai for ai in absent_idxs if meta[ai]["caption"] not in in_caps]
        if not cand:
            return None
        query_caption = meta[int(cand[0])]["caption"]
        position = None
        ans_txt = "No"

    q_short = _fmt_short_cap(query_caption, n=8)
    Q = f"Is '{q_short}' present in the audio?"
    answer = f"<answer>{ans_txt}</answer>"
    extra = {"is_present": bool(is_present), "query_caption": q_short,
             "presence_position": position}
    return Q, think, answer, [], extra


# ── Per-sample generator ─────────────────────────────────────────────────────

def generate_one(args):
    idx, seed, subtask, crop_mode, output_dir, split, prefix = args
    rng = np.random.RandomState(seed)
    is_poly = bool(rng.random() < POLY_RATIO)   # orthogonal: overlap this sample?
    meta = _resources["meta"]
    is_speech = _resources["is_speech"]
    is_ambient= _resources["is_ambient"]
    N = len(meta)

    sample_id = f"{prefix}_{subtask}_{idx+1:06d}"
    wav_path = os.path.join(output_dir, "audio", split, f"{sample_id}.wav")
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)

    try:
        # Pick target — avoid speech/ambient, restrict to allowed caption_type clips
        _ai = _resources.get("allowed_idxs")
        for _try in range(20):
            target_idx = int(_ai[rng.randint(0, len(_ai))]) if _ai is not None and len(_ai) else int(rng.randint(0, N))
            if not is_speech[target_idx] and not is_ambient[target_idx]:
                break
        else:
            return {"sample_id": sample_id, "success": False, "error": "no valid target after 20 tries"}

        # Sample target audio duration + retry up to 3 times to fit [10, 60]
        clips = None
        fg_audio = None
        layout = None
        for attempt in range(3):
            target_dur = float(rng.uniform(TOTAL_DURATION_MIN, TOTAL_DURATION_MAX))

            if subtask == "ordering":
                n_events = _pick_n_events_for_duration(target_dur, crop_mode, rng)
                clips_try = gen_type_A(target_idx, n_events, crop_mode, rng, target_total_dur=target_dur)
                gen_query = gen_query_ordering
            elif subtask == "duration":
                n_events = _pick_n_events_for_duration(target_dur, "varied", rng)
                clips_try = gen_type_A(target_idx, n_events, "varied", rng, target_total_dur=target_dur)
                gen_query = gen_query_duration
            elif subtask == "nth":
                # Estimate total events from target_dur for budget; both instances + distractors
                total_events = _pick_n_events_for_duration(target_dur, crop_mode, rng)
                n_distr = min(2, max(1, total_events // 3))
                n_instances = max(2, total_events - n_distr)
                clips_try = gen_type_B(target_idx, n_instances, n_distr, crop_mode, rng,
                                       target_total_dur=target_dur)
                gen_query = gen_query_nth
            elif subtask == "counting":
                # UNIFORM/diverse count by default — the ANSWER axis (occurrence &
                # distinct) is balanced over the full range so the model counts ANY
                # number robustly (not biased toward the common 1-2). This is a
                # capability choice (de-bias the model), NOT matching the skewed
                # real-world count frequency. Range 1~8; total capped for length.
                n_instances = int(rng.randint(1, 9))             # occurrence answer 1~8 uniform
                n_distr     = int(rng.randint(0, 8))             # distinct answer = 1+n_distr, 1~8 uniform
                while n_instances + n_distr > 10:                # cap total clips (length)
                    if n_instances > 1 and (n_distr == 0 or rng.random() < 0.5):
                        n_instances -= 1
                    elif n_distr > 0:
                        n_distr -= 1
                    else:
                        break
                N = n_instances + n_distr
                if N == 1:
                    crop_mode = "long"                           # one clip needs long crop to reach 10s
                _lo, _hi = LONG_CROP_RANGE if crop_mode == "long" else SHORT_CROP_RANGE
                cnt_dur = float(rng.uniform(max(10.0, min(N * _lo, 50.0)),
                                            min(60.0, N * _hi)))
                clips_try = gen_type_B(target_idx, n_instances, n_distr, crop_mode, rng,
                                       target_total_dur=cnt_dur)
                gen_query = gen_query_counting
            elif subtask == "presence":
                # 2-6 distinct event classes (Type A); presence query built after loop
                n_events = max(2, _pick_n_events_for_duration(target_dur, crop_mode, rng))
                clips_try = gen_type_A(target_idx, n_events, crop_mode, rng, target_total_dur=target_dur)
                gen_query = None   # handled specially (needs is_present + pool access)
            else:
                return {"sample_id": sample_id, "success": False, "error": f"unknown subtask {subtask}"}

            if clips_try is None or len(clips_try) < 1:
                continue

            # Build audio (poly → concurrent overlapping placement)
            audio_list = [c["audio"] for c in clips_try]
            fg_audio_try, layout_try = _build_audio(audio_list, None, rng, poly=is_poly)
            actual_dur = len(fg_audio_try) / TARGET_SR

            # single-event (one foreground clip) is naturally short; allow >=6s so
            # count=1 / single-sound samples aren't dropped by the 10s floor.
            _min_dur = 6.0 if len(clips_try) == 1 else TOTAL_DURATION_MIN
            if _min_dur <= actual_dur <= TOTAL_DURATION_MAX:
                clips = clips_try
                fg_audio = fg_audio_try
                layout = layout_try
                break

        if clips is None:
            return {"sample_id": sample_id, "success": False,
                    "error": "could not fit duration after 3 attempts"}

        # Mix bg (unrelated faint ambience, always — NOT labeled)
        bg_clips = _pick_bg(target_idx, rng, len(fg_audio) / TARGET_SR)
        fg_audio = _mix_bg(fg_audio, bg_clips, rng)

        # Meaningful sustained bed (nested polyphony): with prob BED_PROB, lay a
        # meaningful continuous sound UNDER the foreground at a VARIABLE span and
        # label it as a 'background' event with its true span (mutates clips+layout).
        # Applied across ALL subtasks: duration sees it as a (possibly-longest)
        # event; ordering shows it but excludes it from before/after; nth counts
        # only 'target'; counting excludes 'background' from distinct (reannotate).
        fg_audio = _apply_bed(fg_audio, clips, layout, target_idx, rng)

        # Generate query, think, answer
        if subtask == "presence":
            is_present = bool(rng.random() >= PRESENCE_NEG_RATIO)
            q_result = gen_query_presence(clips, layout, rng, is_present, target_idx)
        else:
            q_result = gen_query(clips, layout, rng)
        if q_result is None:
            return {"sample_id": sample_id, "success": False, "error": "query gen failed"}
        Q, think, answer, answer_spans = q_result[0], q_result[1], q_result[2], q_result[3]
        extra = q_result[4] if len(q_result) > 4 else {}

        # Save WAV
        audio_int16 = (np.clip(fg_audio, -1, 1) * 32767).astype(np.int16)
        wavfile.write(wav_path, TARGET_SR, audio_int16)

        # Build event_layout output (with caption)
        event_layout_out = []
        for s, e, i in sorted(layout, key=lambda x: x[0]):
            event_layout_out.append({
                "start": float(s),
                "end": float(e),
                "caption": str(clips[i]["caption"]),
                "audiocap_id": int(clips[i]["audiocap_id"]),
                "event_class": str(clips[i].get("event_class", "single")),
                "is_target": bool(clips[i].get("is_target", False)),
            })

        # Convert answer_spans to Python types
        if isinstance(answer_spans, list):
            answer_spans_clean = [[float(s), float(e)] for s, e in answer_spans]
        elif isinstance(answer_spans, tuple) and len(answer_spans) == 2:
            answer_spans_clean = [float(answer_spans[0]), float(answer_spans[1])]
        else:
            answer_spans_clean = answer_spans

        result = {
            "sample_id":      sample_id,
            "success":        True,
            "audio_path":     wav_path,
            "subtask":        str(subtask),
            "crop_mode":      str(crop_mode),
            "query":          Q,
            "think":          think,
            "answer":         answer,
            "answer_spans":   answer_spans_clean,
            "total_duration": round(len(fg_audio) / TARGET_SR, 3),
            "event_layout":   event_layout_out,
            "n_events":       int(len(clips)),
            "is_poly":        is_poly,
        }
        result.update(extra)   # presence: is_present, query_caption, presence_position
        return result

    except Exception as e:
        return {"sample_id": sample_id, "success": False, "error": str(e)}


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--n_samples", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prefix", type=str, default="rsng")
    parser.add_argument("--clip_filter", type=str, default=None, choices=[None,"none","tag","tar","tar_strict"],
                        help="caption_type filter: tar=single_pure; tar_strict=true single-source (no and/comma)")
    parser.add_argument("--fine_granularity", action="store_true",
                        help="Use CASTELLA-aligned fine granularity (shorter crops, shorter total)")
    args = parser.parse_args()

    if args.fine_granularity:
        global SHORT_CROP_RANGE, LONG_CROP_RANGE, TOTAL_DURATION_MIN, TOTAL_DURATION_MAX
        SHORT_CROP_RANGE = SHORT_CROP_RANGE_FINE
        LONG_CROP_RANGE = LONG_CROP_RANGE_FINE
        TOTAL_DURATION_MIN = TOTAL_DURATION_MIN_FINE
        TOTAL_DURATION_MAX = TOTAL_DURATION_MAX_FINE
        print(f"[fine_granularity] crop_short={SHORT_CROP_RANGE}, crop_long={LONG_CROP_RANGE}, total_dur=({TOTAL_DURATION_MIN}, {TOTAL_DURATION_MAX})")

    os.makedirs(os.path.join(args.output_dir, "audio", args.split), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "metadata"), exist_ok=True)

    rng = np.random.RandomState(args.seed)

    # Build per-sample subtask assignment
    subtask_names = list(SUBTASK_DIST.keys())
    if os.environ.get("DISTINCT1") == "1" or os.environ.get("COUNTFIX") == "1":
        subtasks = np.array(["counting"] * args.n_samples)   # all counting
    else:
        subtask_probs = np.array([SUBTASK_DIST[s] for s in subtask_names])
        subtasks = rng.choice(subtask_names, size=args.n_samples, p=subtask_probs)

    # Crop mode per sample (short/long) — duration always 'varied'
    crop_modes = []
    for s in subtasks:
        if s == "duration":
            crop_modes.append("varied")
        else:
            crop_modes.append("short" if rng.random() < SHORT_LONG_RATIO else "long")

    seeds = rng.randint(0, 2**31, size=args.n_samples)

    worker_args = [
        (i, int(seeds[i]), subtasks[i], crop_modes[i],
         args.output_dir, args.split, args.prefix)
        for i in range(args.n_samples)
    ]

    # Run pool
    print(f"Generating {args.n_samples} reasoning samples with {args.workers} workers...")
    print(f"Sub-task distribution:")
    from collections import Counter
    sc = Counter(subtasks)
    for st in subtask_names:
        print(f"  {st}: {sc.get(st, 0)} ({sc.get(st, 0)/args.n_samples*100:.1f}%)")

    from tqdm import tqdm
    with mp.Pool(args.workers, initializer=init_worker,
                 initargs=(EMBS_DIR, SEG_CACHE, TRAIN_JSON, False, False, args.clip_filter)) as pool:
        results = list(tqdm(pool.imap_unordered(generate_one, worker_args),
                            total=args.n_samples))

    successes = [r for r in results if r.get("success")]
    failures = [r for r in results if not r.get("success")]
    print(f"\nSuccess: {len(successes)}, Failed: {len(failures)}")
    if failures:
        print(f"Failure reasons (top 5):")
        from collections import Counter as C
        fr = C([f.get("error", "?")[:60] for f in failures])
        for err, cnt in fr.most_common(5):
            print(f"  ({cnt}) {err}")

    meta_path = os.path.join(args.output_dir, "metadata", f"{args.split}_metadata.json")
    json.dump({"annotation": successes}, open(meta_path, "w"), indent=2, ensure_ascii=False)
    print(f"Saved → {meta_path}")

    # Print sub-task summary
    sub_counts = Counter(s["subtask"] for s in successes)
    print(f"\nSuccessful samples by sub-task:")
    for st in subtask_names:
        print(f"  {st}: {sub_counts.get(st, 0)}")

    durs = [s["total_duration"] for s in successes]
    print(f"\nDuration: min={min(durs):.1f}s  max={max(durs):.1f}s  mean={sum(durs)/len(durs):.1f}s")


if __name__ == "__main__":
    main()
