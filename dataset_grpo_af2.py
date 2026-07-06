"""GRPO dataset for Audio Flamingo 2.

Mirrors `dataset_grpo.GRPODataset` but subclasses `AF2Dataset` so the audio
chunking and prompt assembly stay AF2-native (10s × 12 windows + <audio><SEP>).
"""
from dataset_af2 import AF2Dataset
from dataset_grpo import (
    SUPPORTED_TASKS,
    _parse_timeline_segments,
    _parse_timeline_segments_with_label,
    parse_gt_timestamps,
)


class GRPODatasetAF2(AF2Dataset):
    """AF2Dataset with GRPO-specific solution fields and task filtering.

    Always in eval_mode (no assistant text in input) for GRPO generation.
    """

    def __init__(self, ann_path, processor, tasks=None, format_instruction=None):
        super().__init__(ann_path, processor, format_instruction=format_instruction)
        self.eval_mode = True

        allowed_tasks = set(tasks) if tasks else SUPPORTED_TASKS
        original_len = len(self.annotation)
        self.annotation = [a for a in self.annotation if a.get("task") in allowed_tasks]
        print(f"[GRPODatasetAF2] Filtered {original_len} -> {len(self.annotation)} samples "
              f"(tasks: {allowed_tasks})")

    def __getitem__(self, index):
        ann = self.annotation[index]
        if "text" not in ann:
            ann["text"] = ""

        item = super().__getitem__(index)

        item["duration"] = ann.get("duration", ann.get("total_duration", 0))
        item["recipe_id"] = ann.get("recipe_id", ann.get("source_id", str(index)))
        item["sample_index"] = index

        task = ann.get("task", "grounding")
        text = ann.get("text", "")

        if task == "grounding":
            solution = parse_gt_timestamps(text)
            all_segments = _parse_timeline_segments(text)
            item["solution"] = {
                "answer": None,
                "timestamps": [list(solution)] if solution else [],
                "all_segments": all_segments,
            }
        elif task == "avqa":
            item["solution"] = {
                "answer": None, "timestamps": [],
                "gt_answer": ann.get("gt_answer", None),
                "gt_idx": ann.get("gt_idx", None),
            }
        elif task == "temporal_reasoning":
            all_segments = _parse_timeline_segments(text)
            all_segments_labeled = _parse_timeline_segments_with_label(text)
            item["solution"] = {
                "answer": None, "timestamps": [],
                "all_segments": all_segments,
                "all_segments_labeled": all_segments_labeled,
                "gt_answer": ann.get("gt_answer", None),
                "gt_idx": ann.get("gt_idx", None),
                "subtask": ann.get("subtask", ann.get("subtask_full", "")),
                "Q": ann.get("Q", ""),
            }
        else:
            item["solution"] = ann.get("solution", {"answer": None, "timestamps": []})

        return item

    def collater(self, samples):
        batch = super().collater(samples)
        batch["duration"] = [s.get("duration", 0) for s in samples]
        batch["solution"] = [s.get("solution", None) for s in samples]
        batch["recipe_id"] = [s.get("recipe_id", "") for s in samples]
        batch["sample_index"] = [s.get("sample_index", -1) for s in samples]
        batch["task"] = [s.get("task", "grounding") for s in samples]
        batch["Q"] = [s.get("Q", "") for s in samples]
        return batch
