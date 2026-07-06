"""
GRPO training script for Qwen2Audio Audio Moment Retrieval + Temporal Reasoning.
Supports grounding (single/multi-moment IoU) and temporal reasoning tasks
(ordering, duration, frequency).
"""

import os
import re
import random
import logging
from datetime import datetime

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import hydra
from omegaconf import DictConfig, OmegaConf

import json
from utils import now, setup_logger
from config import Config
from dist_utils import get_rank, init_distributed_mode
from models import load_model
from dataset_grpo import GRPODataset
from dataset import Qwen2AudioDataset
from grpo_trainer_audio import GRPORunner


# ============================================================
# Parsing Helpers
# ============================================================

def parse_timestamp_output(text):
    """Parse predicted timestamps from <answer> tag (supports single & multi-moment).

    Returns list of (start, end) tuples. Empty list if nothing found.
    """
    answer_matches = re.findall(r'<answer>(.*?)</answer>', text, re.DOTALL)
    search_text = answer_matches[-1] if answer_matches else text

    matches = re.findall(r'(\d+\.?\d*)\s*(?:to|and|-|–)\s*(\d+\.?\d*)', search_text, re.IGNORECASE)
    if matches:
        return [(float(s), float(e)) for s, e in matches]
    return []


def parse_answer_tag(text):
    """Parse <answer>...</answer> → raw string content."""
    match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    return match.group(1).strip() if match else ""


# Mapping for English number words to integers
_WORD_TO_NUM = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100,
    "once": 1, "twice": 2, "thrice": 3,
}


def extract_number(text):
    """Extract a number from text, supporting both digits and English number words.

    Returns int or float if found, None otherwise.
    Examples: "3" → 3, "three" → 3, "twenty five" → 25,
              "one hundred" → 100, "two hundred thirty four" → 234
    """
    # First try digit match
    num_match = re.search(r'(\d+\.?\d*)', text)
    if num_match:
        val = num_match.group(1)
        return float(val) if '.' in val else int(val)

    # Fallback: parse English number words
    text_lower = text.lower().strip()
    # Replace hyphens with spaces (e.g., "twenty-five" → "twenty five")
    text_lower = text_lower.replace('-', ' ')
    words = text_lower.split()

    total = 0
    current = 0
    found_any = False

    for word in words:
        if word in _WORD_TO_NUM:
            found_any = True
            val = _WORD_TO_NUM[word]
            if val == 100:
                current = (current if current > 0 else 1) * 100
            else:
                current += val
        elif found_any:
            # Stop at first non-number word after we started parsing
            break

    if found_any:
        total += current
        return total

    return None


def _get_gt_timestamps(sol):
    """Extract GT timestamps from solution dict. Returns list of (start, end)."""
    if sol is None:
        return []
    if isinstance(sol, dict):
        return [tuple(ts) for ts in sol.get("timestamps", [])]
    # Legacy: single tuple (start, end)
    if isinstance(sol, (list, tuple)) and len(sol) == 2 and isinstance(sol[0], (int, float)):
        return [tuple(sol)]
    return []


def _get_gt_answer(sol):
    """Extract GT answer from solution dict."""
    if sol is None:
        return None
    if isinstance(sol, dict):
        return sol.get("answer", None)
    return None


def _get_task(sol, idx, tasks):
    """Get task type for a sample."""
    if tasks and idx < len(tasks):
        return tasks[idx]
    return "grounding"


# ============================================================
# IoU Helpers
# ============================================================

def _compute_iou(pred, gt):
    """Compute IoU between two (start, end) segments."""
    intersection = max(0, min(pred[1], gt[1]) - max(pred[0], gt[0]))
    union = max(pred[1], gt[1]) - min(pred[0], gt[0])
    return intersection / union if union > 0 else 0.0


def _compute_tiou(pred, gt, duration):
    """Compute timestamp-aware IoU (Time-R1 Eq.4).

    tIoU = IoU × (1 - |ts - ts'| / t) × (1 - |te - te'| / t)

    Penalizes predictions that deviate from GT timestamps relative to video duration.
    """
    iou = _compute_iou(pred, gt)
    if iou == 0.0 or duration <= 0:
        return 0.0
    start_penalty = 1.0 - abs(pred[0] - gt[0]) / duration
    end_penalty = 1.0 - abs(pred[1] - gt[1]) / duration
    return iou * max(0.0, start_penalty) * max(0.0, end_penalty)


def _hungarian_mean_tiou(pred_segs, gt_segs, duration):
    """Compute mean tIoU over Hungarian-matched pairs.

    - Matched pairs contribute their actual tIoU (continuous 0~1).
    - Unmatched segments (over/under-prediction) contribute 0.
    - Denominator = max(n_pred, n_gt) → penalizes count mismatch.
    - Reduces to single tIoU when both have 1 segment.

    Returns:
        mean_tiou: float in [0, 1]
    """
    if not pred_segs or not gt_segs:
        return 0.0

    n_pred = len(pred_segs)
    n_gt = len(gt_segs)

    # Build tIoU matrix
    tiou_matrix = np.zeros((n_pred, n_gt))
    for i, p in enumerate(pred_segs):
        for j, g in enumerate(gt_segs):
            tiou_matrix[i, j] = _compute_tiou(p, g, duration)

    # Hungarian matching (maximize tIoU → minimize negative tIoU)
    from scipy.optimize import linear_sum_assignment
    row_ind, col_ind = linear_sum_assignment(-tiou_matrix)

    matched_tiou_sum = sum(tiou_matrix[r, c] for r, c in zip(row_ind, col_ind))
    return matched_tiou_sum / max(n_pred, n_gt)


# ────────────────── Lexical label similarity ──────────────────

_STEM_RULES = [('ies', 'y'), ('ing', ''), ('ed', ''), ('es', ''), ('s', '')]
_LEX_STOPWORDS = {
    'the', 'a', 'an', 'of', 'and', 'or', 'is', 'are', 'was', 'were', 'to',
    'in', 'on', 'at', 'it', 'this', 'that', 'with', 'by', 'for', 'from',
    'sound', 'sounds', 'noise', 'noises', 'occur', 'occurs', 'occurred',
    'audio', 'event', 'events',
}


def _stem(w):
    """Simple suffix-stripping stem (s/es/ed/ing/ies). Keeps tokens >=3 chars."""
    w = w.lower()
    if len(w) <= 3:
        return w
    for suf, rep in _STEM_RULES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)] + rep
    return w


def _lex_tokens(s):
    """Tokenize + stem + filter stopwords / short tokens."""
    if not s:
        return set()
    s = re.sub(r'[^a-zA-Z0-9]+', ' ', str(s).lower())
    return {_stem(t) for t in s.split() if len(t) >= 3 and t not in _LEX_STOPWORDS}


def _lex_sim(label_pred, label_gt):
    """Jaccard lex similarity: |tokens_p ∩ tokens_g| / |tokens_p ∪ tokens_g|.

    Penalizes both verbose predicted labels (extra tokens enlarge the union)
    and incomplete labels (missing tokens shrink the intersection).
    Continuous in [0, 1].

    Earlier versions used a binary 1[overlap>=1] which incentivized verbose
    label generation (any single matching token → full credit). Jaccard fixes
    this reward-hacking path.
    """
    tp = _lex_tokens(label_pred)
    tg = _lex_tokens(label_gt)
    if not tg or not tp:
        return 0.0
    return len(tp & tg) / len(tp | tg)


def _hungarian_mean_tiou_lex(pred_segs_lbl, gt_segs_lbl, duration):
    """Sequential Hungarian matching: boundary-first, then label-weighted score.

    Step 1: Hungarian matching on tIoU only (which predicted span tries to
            cover which GT event).
    Step 2: For each matched pair, score = tIoU × lex_sim(labels).

    Reads as: "Among segments we identified by boundary, did we also name
    them correctly?" — paper-friendly narrative.

    Inputs:
        pred_segs_lbl: list of (start, end, label_str)
        gt_segs_lbl:   list of (start, end, label_str)
    Returns:
        H_joint in [0, 1]
    """
    if not pred_segs_lbl or not gt_segs_lbl:
        return 0.0
    n_pred, n_gt = len(pred_segs_lbl), len(gt_segs_lbl)

    # Step 1: boundary-only tIoU matrix
    tiou_matrix = np.zeros((n_pred, n_gt))
    for i, p in enumerate(pred_segs_lbl):
        for j, g in enumerate(gt_segs_lbl):
            tiou_matrix[i, j] = _compute_tiou((p[0], p[1]), (g[0], g[1]), duration)

    # Step 2: Hungarian on boundary
    from scipy.optimize import linear_sum_assignment
    row_ind, col_ind = linear_sum_assignment(-tiou_matrix)

    # Step 3: weighted score over matched pairs
    score = 0.0
    for r, c in zip(row_ind, col_ind):
        score += tiou_matrix[r, c] * _lex_sim(pred_segs_lbl[r][2], gt_segs_lbl[c][2])
    return score / max(n_pred, n_gt)


def _hungarian_mean_tiou_lex_gtnorm(pred_segs_lbl, gt_segs_lbl, duration):
    """Same as _hungarian_mean_tiou_lex but normalized by the number of GT
    (relevant) segments instead of max(n_pred, n_gt).

    Used by the answer-segment-only reward: we only care whether the
    reasoning-relevant GT events are well grounded, not how many other
    (distractor) segments the model also generated. Predicted spans beyond
    the relevant GT are ignored (Hungarian picks the best pred per GT).
    """
    if not pred_segs_lbl or not gt_segs_lbl:
        return 0.0
    n_pred, n_gt = len(pred_segs_lbl), len(gt_segs_lbl)
    tiou_matrix = np.zeros((n_pred, n_gt))
    for i, p in enumerate(pred_segs_lbl):
        for j, g in enumerate(gt_segs_lbl):
            tiou_matrix[i, j] = _compute_tiou((p[0], p[1]), (g[0], g[1]), duration)
    from scipy.optimize import linear_sum_assignment
    row_ind, col_ind = linear_sum_assignment(-tiou_matrix)
    score = 0.0
    for r, c in zip(row_ind, col_ind):
        score += tiou_matrix[r, c] * _lex_sim(pred_segs_lbl[r][2], gt_segs_lbl[c][2])
    return score / n_gt  # normalize by relevant-GT count only


def _extract_quoted_event(q):
    """Extract the single/double-quoted event phrase from a reasoning question
    (e.g., the X in "count of 'X' occurrences" or "follows 'X'"). Longest match."""
    if not q:
        return None
    cands = re.findall(r"'([^']+)'", q) + re.findall(r'"([^"]+)"', q)
    return max(cands, key=len) if cands else None


def _relevant_gt_segments(gt_segs_lbl, subtask, q, gt_answer):
    """Return the subset of GT segments relevant to the reasoning question.

    - counting (distinct & instance): full timeline. Counting requires
      perceiving occurrences across the whole timeline, so the "answer-relevant"
      segment is not well-defined; we keep all segments.
    - duration / position / ordering: the single segment whose label best matches
      the answer event (the event the answer refers to).

    Note: the v4 timeline appends a one-sentence rationale to the LAST segment's
    label; Jaccard argmax still selects the answer segment because the answer
    caption dominates the token overlap. Falls back to the full timeline only if
    no segment shares any content token with the answer.
    """
    st = (subtask or "").lower()
    if not gt_segs_lbl:
        return gt_segs_lbl

    # counting (both) -> whole timeline (occurrence/distinct counting needs all)
    if "count" in st or "distinct" in st or "instance" in st:
        return gt_segs_lbl

    # duration / position / ordering -> the answer-event segment (single best match)
    target = gt_answer
    if not target:
        return gt_segs_lbl
    scored = [(g, _lex_sim(target, g[2])) for g in gt_segs_lbl]
    best = max(scored, key=lambda x: x[1])
    return [best[0]] if best[1] > 0 else gt_segs_lbl


# ============================================================
# Reward Functions
# ============================================================

def tiou_reward(completions, solution, durations, **kwargs):
    """Reward: tIoU (Time-R1 Eq.4) with Hungarian matching for multi-moment.
    Only applies to grounding task. Returns None for non-grounding samples."""
    tasks = kwargs.get("tasks", None)
    rewards = []
    for i, (content, sol, dur) in enumerate(zip(completions, solution, durations)):
        task = _get_task(None, i, tasks)
        if task != "grounding":
            rewards.append(None)  # skip non-grounding
            continue

        reward = 0.0
        gt_timestamps = _get_gt_timestamps(sol)
        if not gt_timestamps:
            rewards.append(reward)
            continue

        duration = float(dur) if dur else 0.0
        pred_segs = parse_timestamp_output(content)
        if pred_segs and duration > 0:
            reward = _hungarian_mean_tiou(pred_segs, gt_timestamps, duration)

        rewards.append(reward)
    return rewards


def format_reward(completions, solution=None, **kwargs):
    """Reward: format compliance, task-aware.
    - grounding (AMR nothink): requires only <answer>...</answer>.
    - reasoning/temporal_reasoning: requires BOTH <think>...</think> and <answer>...</answer> in order.
    - default: same as reasoning (requires both).
    """
    tasks = kwargs.get("tasks", None)
    pattern_both = re.compile(r'.*?<think>.*?</think>\s*<answer>.*?</answer>.*', re.DOTALL)
    pattern_answer = re.compile(r'.*?<answer>.*?</answer>.*', re.DOTALL)

    rewards = []
    for i, content in enumerate(completions):
        task = _get_task(None, i, tasks)
        if task == "grounding":
            ok = bool(pattern_answer.fullmatch(content) or pattern_answer.match(content))
        else:
            ok = bool(pattern_both.fullmatch(content) or pattern_both.match(content))
        rewards.append(1.0 if ok else 0.0)
    # Keep original return path below disabled (replaced by task-aware logic)
    return rewards

    pattern = re.compile(r'\s*<think>.*?</think>\s*<answer>.*?</answer>\s*', re.DOTALL)

    rewards = []
    for content in completions:
        match = re.fullmatch(pattern, content)
        rewards.append(1.0 if match else 0.0)

    return rewards


def center_distance_reward(completions, solution, durations, **kwargs):
    """Reward: Gaussian decay based on center distance (supports multi-moment).

    Hungarian matching → matched pairs의 center distance 평균.
    Unmatched segments는 penalty로 max distance 부여.
    """
    sigma_ratio = kwargs.get("center_sigma_ratio", 0.1)
    rewards = []
    for content, sol, dur in zip(completions, solution, durations):
        reward = 0.0
        gt_timestamps = _get_gt_timestamps(sol)
        if not gt_timestamps or dur <= 0:
            rewards.append(reward)
            continue

        pred_segs = parse_timestamp_output(content)
        if not pred_segs:
            rewards.append(reward)
            continue

        sigma = dur * sigma_ratio

        from scipy.optimize import linear_sum_assignment
        n_pred, n_gt = len(pred_segs), len(gt_timestamps)
        iou_matrix = np.zeros((n_pred, n_gt))
        for i, p in enumerate(pred_segs):
            for j, g in enumerate(gt_timestamps):
                iou_matrix[i, j] = _compute_iou(p, g)
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        # Matched pairs의 center distance
        dists = []
        for r, c in zip(row_ind, col_ind):
            cp = (pred_segs[r][0] + pred_segs[r][1]) / 2
            cg = (gt_timestamps[c][0] + gt_timestamps[c][1]) / 2
            dists.append(abs(cp - cg))
        # Unmatched segments → duration을 penalty distance로
        n_unmatched = max(n_pred, n_gt) - len(row_ind)
        dists.extend([dur] * n_unmatched)

        avg_d = np.mean(dists)
        reward = float(np.exp(-(avg_d ** 2) / (2 * sigma ** 2)))

        rewards.append(reward)
    return rewards


def answer_reward(completions, solution, durations, **kwargs):
    """Reward: task-specific answer correctness.
    - ordering: exact match (0 or 1)
    - duration: max(0, 1 - |pred - gt| / gt)
    - frequency: asymmetric penalty (under-predict: 1x, over-predict: 2x)
    """
    tasks = kwargs.get("tasks", None)
    rewards = []

    for i, (content, sol) in enumerate(zip(completions, solution)):
        gt_answer = _get_gt_answer(sol)
        if gt_answer is None:
            rewards.append(0.0)
            continue

        pred_text = parse_answer_tag(content)
        if not pred_text:
            rewards.append(0.0)
            continue

        task = _get_task(None, i, tasks)

        if task == "ordering":
            # A/B label match (case-insensitive, strip)
            pred_label = pred_text.strip().upper()
            gt_label = str(gt_answer).strip().upper()
            # Extract just the first A or B from prediction
            label_match = re.search(r'\b([AB])\b', pred_label)
            if label_match:
                reward = 1.0 if label_match.group(1) == gt_label else 0.0
            else:
                reward = 0.0

        elif task == "duration":
            # "How long does X last?" → numeric comparison (supports digits and English number words)
            pred_val = extract_number(pred_text)
            if pred_val is not None and isinstance(gt_answer, (int, float)) and gt_answer > 0:
                pred_val = float(pred_val)
                reward = max(0.0, 1.0 - abs(pred_val - gt_answer) / gt_answer)
            else:
                reward = 0.0

        elif task == "frequency":
            # Parse integer from prediction (supports digits and English number words)
            pred_val = extract_number(pred_text)
            if pred_val is not None and gt_answer > 0:
                pred_val = int(pred_val)
                diff = pred_val - gt_answer
                if diff <= 0:  # under-predict (more lenient)
                    reward = max(0.0, 1.0 - abs(diff) / gt_answer)
                else:  # over-predict (2x penalty)
                    reward = max(0.0, 1.0 - 2.0 * abs(diff) / gt_answer)
            else:
                reward = 0.0

        else:
            reward = 0.0

        rewards.append(reward)
    return rewards


def _parse_think_segments(text):
    """Parse all (start, end) segments from <think> block in model output.

    Supports both segment formats:
        - "X.X to Y.Y :"     (legacy)
        - "X.X-Y.Ys:"         (v7 cold-start format)

    Tries closed <think>...</think>, then open-ended <think>... (truncated rollouts).
    """
    match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    if not match:
        match = re.search(r'<think>(.*)', text, re.DOTALL)
    if not match:
        return []
    content = match.group(1)
    segments = []
    for m in re.finditer(r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:', content):
        s, e = float(m.group(1)), float(m.group(2))
        if e > s:
            segments.append((s, e))
    return segments


def _parse_think_segments_with_label(text):
    """Parse all (start, end, label) tuples from <think> block in model output.

    Label = text after timestamp until next timestamp (or end). Used by
    label-aware Hungarian matching for joint boundary+label reward.
    """
    match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    if not match:
        match = re.search(r'<think>(.*)', text, re.DOTALL)
    if not match:
        return []
    content = match.group(1)
    pattern = r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*(.*?)(?=\s*\d+\.?\d*\s*(?:to|-)\s*\d+\.?\d*\s*s?\s*:|$)'
    out = []
    for m in re.finditer(pattern, content, re.DOTALL):
        s, e = float(m.group(1)), float(m.group(2))
        lbl = m.group(3).strip().rstrip('.').strip()
        if e > s:
            out.append((s, e, lbl))
    return out


def timeline_reward(completions, solution, durations, **kwargs):
    """Reward: hungarian-matched tIoU between <think> segments and GT full timeline.

    Compares model's <think> timeline prediction against GT all_segments
    using hungarian matching with tIoU (same as answer tIoU but for think).
    """
    rewards = []
    for content, sol, dur in zip(completions, solution, durations):
        reward = 0.0
        if sol is None:
            rewards.append(reward)
            continue

        gt_all_segments = sol.get("all_segments", [])
        if not gt_all_segments:
            rewards.append(reward)
            continue

        duration = float(dur) if dur else 0.0
        gt_segs = [tuple(s) for s in gt_all_segments]
        pred_segs = _parse_think_segments(content)

        if pred_segs and duration > 0:
            reward = _hungarian_mean_tiou(pred_segs, gt_segs, duration)

        rewards.append(reward)
    return rewards


def avqa_accuracy_reward(completions, solution, **kwargs):
    """Reward: AVQA multiple-choice accuracy.

    Extracts text from <answer> tag and compares against GT string (exact match).
    R1-AQA style: student_answer == ground_truth.
    GT format: dict with "gt_answer": "(A) Speedboat"
    """
    tasks = kwargs.get("tasks", None)
    rewards = []
    for i, (content, sol) in enumerate(zip(completions, solution)):
        task = _get_task(None, i, tasks)
        if task not in ("avqa", "temporal_reasoning"):
            rewards.append(None)  # skip non-QA tasks
            continue

        # Get GT answer string
        gt_answer = None
        if isinstance(sol, dict):
            gt_answer = sol.get("gt_answer", sol.get("answer", None))
        if gt_answer is None:
            rewards.append(0.0)
            continue

        # Extract predicted text from <answer> tag
        pred_text = parse_answer_tag(content)
        if not pred_text:
            rewards.append(0.0)
            continue

        # Exact string match (R1-AQA style)
        pred_clean = pred_text.strip().rstrip('.')
        gt_clean = str(gt_answer).strip().rstrip('.')
        if pred_clean == gt_clean:
            rewards.append(1.0)
        else:
            rewards.append(0.0)

    return rewards


def _normalize_text(s):
    """Lowercase + strip + collapse whitespace + drop trailing punctuation."""
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(".,!?;:'\"")
    return s


# Stats from last reasoning_gated_reward call. Attached as function attribute
# (vs module global) so it's the SAME object across `__main__` and re-imported
# `grpo_audio` module — required when grpo_audio.py is launched as torchrun
# entry script.


def reasoning_gated_reward(completions, solution, durations, **kwargs):
    """Reasoning reward: answer_correct × exp(-β × (1 − HungarianTimelineScore)).

    Exponential penalty smoothly decays the reward as timeline faithfulness
    drops, while keeping the answer-correctness gate intact (reward = 0 when
    answer is wrong). β controls how harshly timeline error is penalized.

    Only applies to reasoning_* / temporal_reasoning tasks. Returns None for
    grounding so the trainer masks it out.

    Params (via kwargs / reward_kwargs):
        beta: float in (0, ∞), default 1.0. Larger = stronger penalty.

    answer_correct: pred <answer> matches gt_answer (normalized) → 1 / 0.
    HungarianTimelineScore: Hungarian-matched tIoU between <think> segments
        and gt all_segments. Each pairwise tIoU includes endpoint
        normalization (Time-R1 Eq.4) so segment-level errors are penalized
        directly.
    """
    tasks = kwargs.get("tasks", None)
    beta = float(kwargs.get("beta_timeline", 1.0))
    rewards = []

    # Accumulate per-component stats over reasoning samples only (skip None entries).
    sum_answer = 0.0
    sum_timeline = 0.0
    sum_exp = 0.0
    n_reasoning = 0

    for i, (content, sol, dur) in enumerate(zip(completions, solution, durations)):
        task = _get_task(None, i, tasks)
        is_reasoning = (task is not None) and (
            task.startswith("reasoning_") or task == "temporal_reasoning"
        )
        if not is_reasoning:
            rewards.append(None)
            continue

        if sol is None or not isinstance(sol, dict):
            rewards.append(0.0)
            n_reasoning += 1
            continue

        gt_answer = sol.get("gt_answer", None)
        gt_all_segments = sol.get("all_segments", [])

        # Answer correctness (MCQ choice text match)
        pred_text = parse_answer_tag(content)
        if not pred_text or gt_answer is None:
            rewards.append(0.0)
            n_reasoning += 1
            continue
        answer_correct = 1.0 if _normalize_text(pred_text) == _normalize_text(gt_answer) else 0.0

        # Always compute timeline (for tracking even on wrong answers).
        duration = float(dur) if dur else 0.0
        pred_segs = _parse_think_segments(content)
        gt_segs = [tuple(s) for s in gt_all_segments]
        if pred_segs and gt_segs and duration > 0:
            timeline_score = _hungarian_mean_tiou(pred_segs, gt_segs, duration)
        else:
            timeline_score = 0.0

        # Exponential decay on timeline error.
        exp_factor = float(np.exp(-beta * (1.0 - timeline_score)))

        # Final reward: gate × exp factor.
        reward = answer_correct * exp_factor

        # Accumulate stats (over ALL reasoning samples, including wrong answer).
        sum_answer += answer_correct
        sum_timeline += timeline_score
        sum_exp += exp_factor
        n_reasoning += 1

        rewards.append(reward)

    # Publish to function attribute (trainer reads from this).
    reasoning_gated_reward.stats = {
        "answer_correct": (sum_answer / n_reasoning) if n_reasoning > 0 else 0.0,
        "timeline_score": (sum_timeline / n_reasoning) if n_reasoning > 0 else 0.0,
        "exp_factor": (sum_exp / n_reasoning) if n_reasoning > 0 else 0.0,
        "n": n_reasoning,
    }
    return rewards


# Initialize stats attribute on the function (so trainer access never KeyErrors).
reasoning_gated_reward.stats = {"answer_correct": 0.0, "timeline_score": 0.0, "exp_factor": 0.0, "n": 0}


def reasoning_gated_lex_reward(completions, solution, durations, **kwargs):
    """Reasoning reward with label-aware Hungarian (Option C, Design B).

    Same gating and exponential shape as reasoning_gated_reward, but the
    timeline score is computed by:
      1) Hungarian-match predicted vs GT segments on boundary tIoU.
      2) For each matched pair, weight by lexical similarity of labels
         (lemma-aware token overlap; binary).
      3) H_joint = mean(tIoU * lex) / max(n_pred, n_gt).

    Reward = answer_correct × exp(-β × (1 − H_joint)).

    Requires GT to provide 'all_segments_labeled' (list of [s,e,label]) in
    sol. Falls back to plain Hungarian tIoU (label sim = 1) if labels missing.

    Only applies to reasoning_* / temporal_reasoning. Returns None otherwise.
    """
    tasks = kwargs.get("tasks", None)
    beta = float(kwargs.get("beta_timeline", 1.0))
    rewards = []

    sum_answer = 0.0
    sum_timeline = 0.0
    sum_exp = 0.0
    sum_lex_only = 0.0  # mean lex_sim over matched pairs (diagnostic)
    n_reasoning = 0

    for i, (content, sol, dur) in enumerate(zip(completions, solution, durations)):
        task = _get_task(None, i, tasks)
        is_reasoning = (task is not None) and (
            task.startswith("reasoning_") or task == "temporal_reasoning"
        )
        if not is_reasoning:
            rewards.append(None)
            continue

        if sol is None or not isinstance(sol, dict):
            rewards.append(0.0)
            n_reasoning += 1
            continue

        gt_answer = sol.get("gt_answer", None)
        gt_segs_lbl = sol.get("all_segments_labeled", [])
        # Fallback: if no labeled GT, treat lex=1 (pure boundary)
        if not gt_segs_lbl:
            gt_plain = sol.get("all_segments", [])
            gt_segs_lbl = [(s[0], s[1], "") for s in gt_plain]

        pred_text = parse_answer_tag(content)
        if not pred_text or gt_answer is None:
            rewards.append(0.0)
            n_reasoning += 1
            continue
        answer_correct = 1.0 if _normalize_text(pred_text) == _normalize_text(gt_answer) else 0.0

        duration = float(dur) if dur else 0.0
        pred_segs_lbl = _parse_think_segments_with_label(content)
        if pred_segs_lbl and gt_segs_lbl and duration > 0:
            timeline_score = _hungarian_mean_tiou_lex(pred_segs_lbl, gt_segs_lbl, duration)
            # Diagnostic: pure lex over matched pairs (boundary tIoU>0)
            try:
                tm = np.zeros((len(pred_segs_lbl), len(gt_segs_lbl)))
                for ii, p in enumerate(pred_segs_lbl):
                    for jj, g in enumerate(gt_segs_lbl):
                        tm[ii, jj] = _compute_tiou((p[0], p[1]), (g[0], g[1]), duration)
                from scipy.optimize import linear_sum_assignment
                ri, ci = linear_sum_assignment(-tm)
                lex_vals = [_lex_sim(pred_segs_lbl[r][2], gt_segs_lbl[c][2])
                            for r, c in zip(ri, ci) if tm[r, c] > 0]
                lex_only = (sum(lex_vals) / len(lex_vals)) if lex_vals else 0.0
            except Exception:
                lex_only = 0.0
        else:
            timeline_score = 0.0
            lex_only = 0.0

        exp_factor = float(np.exp(-beta * (1.0 - timeline_score)))
        reward = answer_correct * exp_factor

        sum_answer += answer_correct
        sum_timeline += timeline_score
        sum_exp += exp_factor
        sum_lex_only += lex_only
        n_reasoning += 1

        rewards.append(reward)

    reasoning_gated_lex_reward.stats = {
        "answer_correct": (sum_answer / n_reasoning) if n_reasoning > 0 else 0.0,
        "timeline_score": (sum_timeline / n_reasoning) if n_reasoning > 0 else 0.0,
        "exp_factor": (sum_exp / n_reasoning) if n_reasoning > 0 else 0.0,
        "lex_only": (sum_lex_only / n_reasoning) if n_reasoning > 0 else 0.0,
        "n": n_reasoning,
    }
    return rewards


reasoning_gated_lex_reward.stats = {
    "answer_correct": 0.0, "timeline_score": 0.0, "exp_factor": 0.0,
    "lex_only": 0.0, "n": 0,
}


def reasoning_gated_lex_card_reward(completions, solution, durations, **kwargs):
    """reasoning_gated_lex with an explicit cardinality (count-recall) penalty.

    Identical to reasoning_gated_lex_reward, except the timeline score is reduced
    by a segment-count mismatch term BEFORE the exponential gate:
        H_card = clip(H_joint - card_lambda * |n_pred - n_gt| / max(1, n_gt), 0, 1)
        reward = answer_correct * exp(-beta * (1 - H_card))

    Motivation: the mean-quality H_joint only weakly penalizes UNDER-counting
    (when n_pred < n_gt the denominator is fixed at n_gt, so dropping segments
    just lowers the achievable ceiling), letting the model trade recall for
    per-segment precision. On counting subtasks this decouples the timeline from
    the emitted count. This term penalizes |n_pred - n_gt| symmetrically and is
    self-targeting: mismatch is large for counting (n_pred << n_gt) and small for
    low-cardinality subtasks (order/duration/position) where n_pred ~= n_gt.

    card_lambda from reward_kwargs (default 0.5). Only applies to reasoning_* /
    temporal_reasoning; returns None otherwise.
    """
    tasks = kwargs.get("tasks", None)
    beta = float(kwargs.get("beta_timeline", 1.0))
    card_lambda = float(kwargs.get("card_lambda", 0.5))
    rewards = []

    sum_answer = 0.0
    sum_timeline = 0.0
    sum_exp = 0.0
    sum_card = 0.0  # mean cardinality penalty (diagnostic)
    n_reasoning = 0

    for i, (content, sol, dur) in enumerate(zip(completions, solution, durations)):
        task = _get_task(None, i, tasks)
        is_reasoning = (task is not None) and (
            task.startswith("reasoning_") or task == "temporal_reasoning"
        )
        if not is_reasoning:
            rewards.append(None)
            continue

        if sol is None or not isinstance(sol, dict):
            rewards.append(0.0)
            n_reasoning += 1
            continue

        gt_answer = sol.get("gt_answer", None)
        gt_segs_lbl = sol.get("all_segments_labeled", [])
        if not gt_segs_lbl:
            gt_plain = sol.get("all_segments", [])
            gt_segs_lbl = [(s[0], s[1], "") for s in gt_plain]

        pred_text = parse_answer_tag(content)
        if not pred_text or gt_answer is None:
            rewards.append(0.0)
            n_reasoning += 1
            continue
        answer_correct = 1.0 if _normalize_text(pred_text) == _normalize_text(gt_answer) else 0.0

        duration = float(dur) if dur else 0.0
        pred_segs_lbl = _parse_think_segments_with_label(content)
        if pred_segs_lbl and gt_segs_lbl and duration > 0:
            timeline_score = _hungarian_mean_tiou_lex(pred_segs_lbl, gt_segs_lbl, duration)
        else:
            timeline_score = 0.0

        n_pred = len(pred_segs_lbl)
        n_gt = len(gt_segs_lbl)
        card_pen = card_lambda * abs(n_pred - n_gt) / max(1, n_gt)
        h_card = max(0.0, min(1.0, timeline_score - card_pen))

        exp_factor = float(np.exp(-beta * (1.0 - h_card)))
        reward = answer_correct * exp_factor

        sum_answer += answer_correct
        sum_timeline += timeline_score
        sum_exp += exp_factor
        sum_card += card_pen
        n_reasoning += 1

        rewards.append(reward)

    reasoning_gated_lex_card_reward.stats = {
        "answer_correct": (sum_answer / n_reasoning) if n_reasoning > 0 else 0.0,
        "timeline_score": (sum_timeline / n_reasoning) if n_reasoning > 0 else 0.0,
        "exp_factor": (sum_exp / n_reasoning) if n_reasoning > 0 else 0.0,
        "card_pen": (sum_card / n_reasoning) if n_reasoning > 0 else 0.0,
        "n": n_reasoning,
    }
    return rewards


reasoning_gated_lex_card_reward.stats = {
    "answer_correct": 0.0, "timeline_score": 0.0, "exp_factor": 0.0,
    "card_pen": 0.0, "n": 0,
}


def reasoning_gated_lex_answerseg_reward(completions, solution, durations, **kwargs):
    """Ablation: answer-segment-only timeline reward.

    Identical to reasoning_gated_lex_reward except the timeline score is computed
    over ONLY the reasoning-relevant GT segments (the events the question/answer
    depends on), normalized by the number of relevant segments. Distractor
    segments are not scored. counting_distinct keeps the full timeline since the
    answer requires perceiving all distinct events.

    Tests whether full-timeline scoring (default) is better than scoring only the
    answer-relevant span.
    """
    tasks = kwargs.get("tasks", None)
    beta = float(kwargs.get("beta_timeline", 1.0))
    rewards = []
    sum_answer = sum_timeline = sum_exp = 0.0
    n_reasoning = 0

    for i, (content, sol, dur) in enumerate(zip(completions, solution, durations)):
        task = _get_task(None, i, tasks)
        is_reasoning = (task is not None) and (
            task.startswith("reasoning_") or task == "temporal_reasoning"
        )
        if not is_reasoning:
            rewards.append(None)
            continue
        if sol is None or not isinstance(sol, dict):
            rewards.append(0.0); n_reasoning += 1; continue

        gt_answer = sol.get("gt_answer", None)
        gt_segs_lbl = sol.get("all_segments_labeled", [])
        if not gt_segs_lbl:
            gt_plain = sol.get("all_segments", [])
            gt_segs_lbl = [(s[0], s[1], "") for s in gt_plain]

        pred_text = parse_answer_tag(content)
        if not pred_text or gt_answer is None:
            rewards.append(0.0); n_reasoning += 1; continue
        answer_correct = 1.0 if _normalize_text(pred_text) == _normalize_text(gt_answer) else 0.0

        # restrict GT to reasoning-relevant segments
        rel_gt = _relevant_gt_segments(
            gt_segs_lbl, sol.get("subtask", ""), sol.get("Q", ""), gt_answer
        )

        duration = float(dur) if dur else 0.0
        pred_segs_lbl = _parse_think_segments_with_label(content)
        if pred_segs_lbl and rel_gt and duration > 0:
            timeline_score = _hungarian_mean_tiou_lex_gtnorm(pred_segs_lbl, rel_gt, duration)
        else:
            timeline_score = 0.0

        exp_factor = float(np.exp(-beta * (1.0 - timeline_score)))
        reward = answer_correct * exp_factor
        sum_answer += answer_correct; sum_timeline += timeline_score; sum_exp += exp_factor
        n_reasoning += 1
        rewards.append(reward)

    reasoning_gated_lex_answerseg_reward.stats = {
        "answer_correct": (sum_answer / n_reasoning) if n_reasoning > 0 else 0.0,
        "timeline_score": (sum_timeline / n_reasoning) if n_reasoning > 0 else 0.0,
        "exp_factor": (sum_exp / n_reasoning) if n_reasoning > 0 else 0.0,
        "n": n_reasoning,
    }
    return rewards


reasoning_gated_lex_answerseg_reward.stats = {
    "answer_correct": 0.0, "timeline_score": 0.0, "exp_factor": 0.0, "n": 0,
}


def reasoning_additive_reward(completions, solution, durations, **kwargs):
    """Reasoning additive reward (ablation): R = α × answer_correct + (1−α) × HungarianTimelineScore.
    NO gate — answer and timeline contribute independently. α defaults 0.5.
    Returns None for non-reasoning samples.
    """
    tasks = kwargs.get("tasks", None)
    alpha = float(kwargs.get("alpha", 0.5))
    rewards = []
    for i, (content, sol, dur) in enumerate(zip(completions, solution, durations)):
        task = _get_task(None, i, tasks)
        is_reasoning = (task is not None) and (
            task.startswith("reasoning_") or task == "temporal_reasoning"
        )
        if not is_reasoning:
            rewards.append(None)
            continue
        if sol is None or not isinstance(sol, dict):
            rewards.append(0.0); continue
        gt_answer = sol.get("gt_answer", None)
        gt_all_segments = sol.get("all_segments", [])
        pred_text = parse_answer_tag(content)
        if not pred_text or gt_answer is None:
            rewards.append(0.0); continue
        ac = 1.0 if _normalize_text(pred_text) == _normalize_text(gt_answer) else 0.0
        duration = float(dur) if dur else 0.0
        pred_segs = _parse_think_segments(content)
        gt_segs = [tuple(s) for s in gt_all_segments]
        if pred_segs and gt_segs and duration > 0:
            tl = _hungarian_mean_tiou(pred_segs, gt_segs, duration)
        else:
            tl = 0.0
        rewards.append(alpha * ac + (1.0 - alpha) * tl)
    return rewards


def reasoning_answer_only_reward(completions, solution, durations, **kwargs):
    """Reasoning answer-only reward (ablation): R = answer_correct only.
    NO timeline component. Returns None for non-reasoning samples."""
    tasks = kwargs.get("tasks", None)
    rewards = []
    for i, (content, sol, dur) in enumerate(zip(completions, solution, durations)):
        task = _get_task(None, i, tasks)
        is_reasoning = (task is not None) and (
            task.startswith("reasoning_") or task == "temporal_reasoning"
        )
        if not is_reasoning:
            rewards.append(None); continue
        if sol is None or not isinstance(sol, dict):
            rewards.append(0.0); continue
        gt_answer = sol.get("gt_answer", None)
        pred_text = parse_answer_tag(content)
        if not pred_text or gt_answer is None:
            rewards.append(0.0); continue
        ac = 1.0 if _normalize_text(pred_text) == _normalize_text(gt_answer) else 0.0
        rewards.append(ac)
    return rewards


REWARD_REGISTRY = {
    "tiou": tiou_reward,
    "format": format_reward,
    "center": center_distance_reward,
    "answer": answer_reward,
    "timeline": timeline_reward,
    "avqa_accuracy": avqa_accuracy_reward,
    "reasoning_gated": reasoning_gated_reward,
    "reasoning_gated_lex": reasoning_gated_lex_reward,
    "reasoning_gated_lex_card": reasoning_gated_lex_card_reward,
    "reasoning_gated_lex_answerseg": reasoning_gated_lex_answerseg_reward,
    "reasoning_additive": reasoning_additive_reward,
    "reasoning_answer_only": reasoning_answer_only_reward,
}


# ============================================================
# Main
# ============================================================

def setup_seeds(config):
    seed = config.seed + get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


@hydra.main(version_base=None, config_path="configs")
def main(hydra_cfg: DictConfig):
    job_id = now()
    OmegaConf.set_struct(hydra_cfg, False)

    cfg = Config.__new__(Config)
    cfg.config = hydra_cfg
    cfg.args = None

    run_config = cfg.config.run
    model_config = cfg.config.model
    data_config = cfg.config.datasets

    # Initialize distributed training
    init_distributed_mode(run_config)
    setup_seeds(run_config)
    setup_logger()

    cfg.pretty_print()

    # Build model & processor
    model, processor = load_model(model_config)

    # Build GRPO config
    grpo_cfg = cfg.config.get("grpo", {})

    # Build datasets: GRPO dataset for train, regular for valid/test.
    # Arch dispatch: qwen2audio (default) vs af2.
    arch = (model_config.get("arch") or "qwen2audio").lower()
    grpo_tasks = grpo_cfg.get("tasks", None)  # e.g. ["ordering", "duration", "frequency"]
    format_instruction = grpo_cfg.get("format_instruction", None)
    if arch == "af2":
        from dataset_grpo_af2 import GRPODatasetAF2
        from dataset_af2 import AF2Dataset
        train_ds_cls, eval_ds_cls = GRPODatasetAF2, AF2Dataset
    elif arch == "qwen3omni":
        from dataset_grpo_qwen3omni import GRPODatasetQwen3Omni
        from dataset_qwen3omni import Qwen3OmniDataset
        train_ds_cls, eval_ds_cls = GRPODatasetQwen3Omni, Qwen3OmniDataset
    else:
        train_ds_cls, eval_ds_cls = GRPODataset, Qwen2AudioDataset
    datasets = {
        "train": train_ds_cls(data_config.train_ann_path, processor, tasks=grpo_tasks,
                              format_instruction=format_instruction),
    }
    if data_config.get("valid_ann_path", None):
        datasets["valid"] = eval_ds_cls(data_config.valid_ann_path, processor,
                                         format_instruction=format_instruction)
    if data_config.get("test_ann_path", None):
        datasets["test"] = eval_ds_cls(data_config.test_ann_path, processor,
                                        format_instruction=format_instruction)

    # Build reward functions
    reward_func_names = grpo_cfg.get("reward_funcs", ["tiou", "format"])
    reward_funcs = [REWARD_REGISTRY[name] for name in reward_func_names]
    logging.info(f"Reward functions: {reward_func_names}")

    # Build frozen reference model for full finetune mode (KL divergence)
    ref_model = None
    use_lora = model_config.get("lora", True)
    beta = grpo_cfg.get("beta", 0.04)
    if not use_lora and beta != 0.0:
        import copy
        logging.info("Full finetune mode: creating frozen reference model for KL divergence")
        ref_model = copy.deepcopy(model)
        ref_model.requires_grad_(False)
        ref_model.eval()
        logging.info("Reference model created and frozen")

    # Build GRPO runner — arch-specific subclass.
    if arch == "af2":
        from grpo_trainer_af2 import GRPORunnerAF2
        runner_cls = GRPORunnerAF2
    elif arch == "qwen3omni":
        from grpo_trainer_qwen3omni import GRPORunnerQwen3Omni
        runner_cls = GRPORunnerQwen3Omni
    else:
        runner_cls = GRPORunner
    runner = runner_cls(cfg, model, processor, datasets, job_id,
                        reward_funcs=reward_funcs, ref_model=ref_model)

    # Train
    runner.train()


if __name__ == "__main__":
    main()
