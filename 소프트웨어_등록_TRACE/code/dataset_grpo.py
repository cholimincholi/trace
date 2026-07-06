"""
GRPO Dataset: extends Qwen2AudioDataset to include ground-truth solution
for reward computation. Supports grounding + temporal reasoning tasks
(ordering, duration, frequency).
Always operates in eval_mode (prompt-only, no answer) for GRPO generation.
"""

import re

from dataset import (
    Qwen2AudioDataset, FORMAT_INSTRUCTION, TASK_PREFIX, TASK_FORMAT_INSTRUCTION,
    FORMAT_INSTRUCTION_NOTHINK, TASK_FORMAT_INSTRUCTION_NOTHINK,
)


SUPPORTED_TASKS = {"grounding", "ordering", "duration", "frequency", "avqa", "temporal_reasoning",
                   "reasoning_ordering", "reasoning_position", "reasoning_counting", "reasoning_duration"}

# ──────────────────────────── GT Parsing ────────────────────────────

def _parse_think_segments(text):
    """Parse all (start, end) segments from <think> block.

    Supports both segment formats:
        - "X.X to Y.Y :"      (legacy)
        - "X.X-Y.Ys:"          (v7 cold-start format)
    """
    think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    if not think_match:
        return []
    content = think_match.group(1)
    segments = []
    for m in re.finditer(r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:', content):
        s, e = float(m.group(1)), float(m.group(2))
        if e > s:
            segments.append([s, e])
    return segments


def _parse_timeline_segments(text):
    """Parse all (start, end) segments from <think> block (no separate <timeline> tag)."""
    return _parse_think_segments(text)


def _parse_timeline_segments_with_label(text):
    """Parse all (start, end, label) tuples from <think> block.

    Label = text between the segment's timestamp and the next segment's timestamp
    (or end of think). Useful for label-aware Hungarian matching.
    """
    think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    content = think_match.group(1) if think_match else text
    pattern = r'(\d+\.?\d*)\s*(?:to|-)\s*(\d+\.?\d*)\s*s?\s*:\s*(.*?)(?=\s*\d+\.?\d*\s*(?:to|-)\s*\d+\.?\d*\s*s?\s*:|$)'
    out = []
    for m in re.finditer(pattern, content, re.DOTALL):
        s, e = float(m.group(1)), float(m.group(2))
        lbl = m.group(3).strip().rstrip('.').strip()
        if e > s:
            out.append([s, e, lbl])
    return out


def parse_gt_timestamps(text):
    """Parse ground-truth start/end timestamps from annotation text (grounding task).

    Supports both formats:
        Old SFT: '... occurs from 41.1-48.1 seconds.'
        CoT:     '<answer>20.9 to 30.8</answer>'
    """
    # Try <answer> tag format first (CoT)
    match = re.search(r'<answer>\s*([\d.]+)\s*(?:to|and|-|–)\s*([\d.]+)\s*</answer>', text)
    if match:
        return (float(match.group(1)), float(match.group(2)))
    # Old SFT format
    match = re.search(r'(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*seconds?', text)
    if match:
        return (float(match.group(1)), float(match.group(2)))
    # Fallback: any "X to Y" pattern
    match = re.search(r'(\d+\.?\d*)\s*(?:to|and|-|–)\s*(\d+\.?\d*)', text, re.IGNORECASE)
    if match:
        return (float(match.group(1)), float(match.group(2)))
    return None


# ──────────────────────────── Dataset ────────────────────────────

class GRPODataset(Qwen2AudioDataset):
    """Qwen2AudioDataset with GRPO-specific fields and task-aware prompts.
    Supports grounding and temporal reasoning tasks.
    Always in eval_mode (no answer in input) for GRPO generation."""

    def __init__(self, ann_path, processor, max_audio_len=30, window_size=30,
                 tasks=None, format_instruction=None):
        super().__init__(ann_path, processor,
                         max_audio_len=max_audio_len, window_size=window_size,
                         format_instruction=format_instruction)

        # Always eval_mode for GRPO (generate, no teacher forcing)
        self.eval_mode = True

        # Filter to supported tasks
        allowed_tasks = set(tasks) if tasks else SUPPORTED_TASKS
        original_len = len(self.annotation)
        self.annotation = [a for a in self.annotation if a.get("task") in allowed_tasks]
        print(f"[GRPODataset] Filtered {original_len} -> {len(self.annotation)} samples "
              f"(tasks: {allowed_tasks})")

    def _build_prompt(self, task, Q=""):
        """Build task-specific prompt with format instruction.

        Supports explicit task dispatch when format_instruction == "by_task":
          - grounding         → [Task: Audio Moment Retrieval] + span instr
          - temporal_reasoning / reasoning_*  → [Task: Audio Reasoning] + think+answer instr
        """
        if Q and task in SUPPORTED_TASKS:
            fi = self.format_instruction
            if fi == "by_task" or fi == "by_task_nothink":
                # Map temporal_reasoning → reasoning_* key family used in TASK_PREFIX.
                key = task
                if key == "temporal_reasoning":
                    key = "reasoning_ordering"  # any reasoning_* shares same prefix/instr
                prefix = TASK_PREFIX.get(key, "")
                if fi == "by_task_nothink":
                    instr = TASK_FORMAT_INSTRUCTION_NOTHINK.get(key, FORMAT_INSTRUCTION_NOTHINK)
                else:
                    instr = TASK_FORMAT_INSTRUCTION.get(key, FORMAT_INSTRUCTION)
                parts = []
                if prefix:
                    parts.append(prefix)
                parts.append(Q)
                if instr:
                    parts.append(instr)
                return "\n".join(parts)
            if fi is False:
                return Q
            instr = fi if isinstance(fi, str) else FORMAT_INSTRUCTION
            return f"{Q}\n{instr}"
        return Q if Q else "Please describe what you hear in the audio."

    def __getitem__(self, index):
        ann = self.annotation[index]

        # For temporal reasoning tasks, "text" may not exist in annotation
        # Set a dummy text so parent __getitem__ doesn't fail
        if "text" not in ann:
            ann["text"] = ""

        item = super().__getitem__(index)

        item["duration"] = ann.get("duration", ann.get("total_duration", 0))
        item["recipe_id"] = ann.get("recipe_id", ann.get("source_id", str(index)))
        item["sample_index"] = index

        task = ann.get("task", "grounding")

        if task == "grounding":
            # Legacy: parse timestamps from text
            solution = parse_gt_timestamps(item["text"])
            # Parse all segments from <think> block (timeline) for timeline reward
            all_segments = _parse_timeline_segments(ann.get("text", ""))
            item["solution"] = {
                "answer": None,
                "timestamps": [list(solution)] if solution else [],
                "all_segments": all_segments,
            }
        elif task == "avqa":
            item["solution"] = {
                "answer": None,
                "timestamps": [],
                "gt_answer": ann.get("gt_answer", None),
                "gt_idx": ann.get("gt_idx", None),
            }
        elif task == "temporal_reasoning":
            all_segments = _parse_timeline_segments(ann.get("text", ""))
            all_segments_labeled = _parse_timeline_segments_with_label(ann.get("text", ""))
            item["solution"] = {
                "answer": None,
                "timestamps": [],
                "all_segments": all_segments,
                "all_segments_labeled": all_segments_labeled,
                "gt_answer": ann.get("gt_answer", None),
                "gt_idx": ann.get("gt_idx", None),
                "subtask": ann.get("subtask", ann.get("subtask_full", "")),
                "Q": ann.get("Q", ""),
            }
        else:
            # Other temporal reasoning tasks (ordering, duration, frequency)
            item["solution"] = ann.get("solution", {"answer": None, "timestamps": []})

        return item

    def collater(self, samples):
        batch = super().collater(samples)

        batch["duration"] = [s.get("duration", 0) for s in samples]
        batch["solution"] = [s.get("solution", None) for s in samples]
        batch["recipe_id"] = [s.get("recipe_id", "") for s in samples]
        batch["sample_index"] = [s.get("sample_index", -1) for s in samples]

        return batch
