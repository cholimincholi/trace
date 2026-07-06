import json
import random

import numpy as np
import torch
from torch.utils.data import Dataset
import soundfile as sf
import librosa


SYSTEM_PROMPT = "You are an audio analysis expert."

FORMAT_INSTRUCTION = (
    "Output the thinking process in <think> </think> "
    "and final answer in <answer> </answer>."
)

# Verbose instruction for reasoning tasks: explicitly asks for events with
# timestamps + step-by-step analysis. Paired with time-reference rationale
# SFT data (no answer-noun leak in <think>).
FORMAT_INSTRUCTION_VERBOSE = (
    "First, identify the sound events with their timestamps in the audio. "
    "Then, reason step-by-step about which event answers the question, "
    "comparing the events on the timeline. "
    "Output your full reasoning (events with timestamps + step-by-step analysis) "
    "in <think>...</think>, and the final answer in <answer>...</answer>."
)

# Explicit task dispatch: prefix tag + format instruction per task family.
# Used when `format_instruction` is set to the sentinel string "by_task".
TASK_PREFIX = {
    "grounding": "[Task: Audio Moment Retrieval]",
    "reasoning_counting": "[Task: Audio Reasoning]",
    "reasoning_ordering": "[Task: Audio Reasoning]",
    "reasoning_position": "[Task: Audio Reasoning]",
    "reasoning_duration": "[Task: Audio Reasoning]",
    "temporal_reasoning": "[Task: Audio Reasoning]",
}
TASK_FORMAT_INSTRUCTION = {
    "grounding": "Output the time span in <answer>start to end</answer> in seconds.",
    "reasoning_counting": FORMAT_INSTRUCTION,
    "reasoning_ordering": FORMAT_INSTRUCTION,
    "reasoning_position": FORMAT_INSTRUCTION,
    "reasoning_duration": FORMAT_INSTRUCTION,
    "temporal_reasoning": FORMAT_INSTRUCTION,
}

# No-think variant: reasoning tasks output ONLY <answer>...</answer>, no <think>.
# Used when `format_instruction` is the sentinel string "by_task_nothink".
# grounding is already no-think, so its instruction is unchanged.
FORMAT_INSTRUCTION_NOTHINK = (
    "Output the final answer in <answer> </answer>."
)
TASK_FORMAT_INSTRUCTION_NOTHINK = {
    "grounding": "Output the time span in <answer>start to end</answer> in seconds.",
    "reasoning_counting": FORMAT_INSTRUCTION_NOTHINK,
    "reasoning_ordering": FORMAT_INSTRUCTION_NOTHINK,
    "reasoning_position": FORMAT_INSTRUCTION_NOTHINK,
    "reasoning_duration": FORMAT_INSTRUCTION_NOTHINK,
    "temporal_reasoning": FORMAT_INSTRUCTION_NOTHINK,
}

SUPPORTED_PROMPT_TASKS = set()  # Use format_instruction param instead


class Qwen2AudioDataset(Dataset):
    def __init__(self, ann_path, processor, max_audio_len=30, window_size=30, format_instruction=None):
        super().__init__()
        self.annotation = json.load(open(ann_path, "r"))["annotation"]
        self.processor = processor
        self.max_audio_len = max_audio_len  # seconds
        self.window_size = window_size  # chunk size in seconds for windowing
        self.sr = 16000
        self.eval_mode = False  # when True, collater omits assistant answer for generation
        self.format_instruction = format_instruction  # e.g., "Output the thinking process in <think>..."

    def __len__(self):
        return len(self.annotation)

    def _load_audio(self, path):
        audio, sr = sf.read(path)
        if len(audio.shape) == 2:
            audio = audio[:, 0]
        if sr != self.sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sr)
        if len(audio) < self.sr:
            audio = np.concatenate((audio, np.zeros(self.sr - len(audio))), axis=0)
        return audio.astype(np.float32)

    def _build_prompt(self, task, Q=""):
        """Build user prompt text (without audio token — added in formatting).

        - format_instruction = "by_task": dispatch on `task` field; add explicit
          task prefix + per-task format instruction.
        - format_instruction = False: return Q as-is (instruction baked in data).
        - format_instruction = str: append that string.
        - format_instruction = None: append default FORMAT_INSTRUCTION.
        """
        if Q:
            fi = self.format_instruction
            if fi == "by_task" or fi == "by_task_nothink":
                prefix = TASK_PREFIX.get(task, "")
                if fi == "by_task_nothink":
                    instr = TASK_FORMAT_INSTRUCTION_NOTHINK.get(task, FORMAT_INSTRUCTION_NOTHINK)
                else:
                    instr = TASK_FORMAT_INSTRUCTION.get(task, FORMAT_INSTRUCTION)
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
        return "Please describe what you hear in the audio."

    def __getitem__(self, index):
        ann = self.annotation[index]

        try:
            audio = self._load_audio(ann["path"])
        except Exception as e:
            print(f"[Dataset] Error reading {ann['path']}: {e}. Skipping.")
            return self.__getitem__((index + 1) % len(self))

        # handle expand_wav (concatenate additional audio segments)
        if "expand_wav" in ann:
            for p in ann["expand_wav"]:
                try:
                    expand_audio = self._load_audio(p)
                    sil = np.zeros(1600, dtype=np.float32)
                    audio = np.concatenate((audio, sil, expand_audio), axis=0)
                except Exception:
                    pass

        # Split audio into window_size-second chunks
        chunk_size = self.sr * self.window_size
        n_chunks = max(1, (len(audio) + chunk_size - 1) // chunk_size)

        chunks = []
        for i in range(n_chunks):
            chunk = audio[i * chunk_size : (i + 1) * chunk_size]
            if len(chunk) < self.sr:  # pad very short last chunk to at least 1s
                chunk = np.concatenate((chunk, np.zeros(self.sr - len(chunk), dtype=np.float32)), axis=0)
            chunks.append(chunk)

        text = ann["text"]
        task = ann.get("task", "audiocaption")
        Q = ann.get("Q", "")
        user_prompt = self._build_prompt(task, Q)

        return {
            "audio_chunks": chunks,       # List[ndarray], each up to window_size seconds
            "n_chunks": n_chunks,
            "text": text,
            "task": task,
            "Q": Q,
            "user_prompt": user_prompt,
            "id": ann["path"],
        }

    def _compute_audio_tokens_per_chunk(self, chunk):
        """Compute how many audio tokens a single chunk produces after Whisper + avg_pool."""
        feat = self.processor.feature_extractor(
            chunk, sampling_rate=self.sr, return_tensors="np",
            return_attention_mask=True, padding="max_length",
        )
        mel_len = int(feat["attention_mask"].sum())
        # Whisper conv2 (stride 2) + avg_pool (stride 2)
        input_length = (mel_len - 1) // 2 + 1
        num_tokens = (input_length - 2) // 2 + 1
        return num_tokens

    def collater(self, samples):
        """
        Collate samples with windowed audio into a batch.
        Each sample may have multiple audio chunks.
        All chunks are stacked for batch processing through audio_tower,
        then split/concat per sample in the model wrapper.
        """
        feature_extractor = self.processor.feature_extractor
        tokenizer = self.processor.tokenizer
        audio_token = self.processor.audio_token  # "<|AUDIO|>"
        audio_token_id = self.processor.audio_token_id

        # Process all chunks through feature_extractor
        all_chunks = []
        n_chunks_list = []
        audio_tokens_per_sample = []

        for s in samples:
            chunks = s["audio_chunks"]
            n_chunks_list.append(s["n_chunks"])
            total_tokens = 0
            for chunk in chunks:
                all_chunks.append(chunk)
                total_tokens += self._compute_audio_tokens_per_chunk(chunk)
            audio_tokens_per_sample.append(total_tokens)

        # Extract mel features for all chunks at once
        audio_inputs = feature_extractor(
            all_chunks, sampling_rate=self.sr, return_tensors="pt",
            return_attention_mask=True, padding="max_length",
        )
        input_features = audio_inputs["input_features"]  # (total_chunks, 128, 3000)
        feature_attention_mask = audio_inputs["attention_mask"]  # (total_chunks, 3000)

        # Build text with expanded audio tokens per sample
        texts = []
        for i, s in enumerate(samples):
            n_audio_tokens = audio_tokens_per_sample[i]
            expanded_audio = audio_token * n_audio_tokens

            if self.eval_mode:
                chat_text = (
                    f"<|im_start|>system\nYou are an audio analysis expert.<|im_end|>\n"
                    f"<|im_start|>user\n"
                    f"Audio 1: <|audio_bos|>{expanded_audio}<|audio_eos|>\n"
                    f"{s['user_prompt']}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
            else:
                chat_text = (
                    f"<|im_start|>system\nYou are an audio analysis expert.<|im_end|>\n"
                    f"<|im_start|>user\n"
                    f"Audio 1: <|audio_bos|>{expanded_audio}<|audio_eos|>\n"
                    f"{s['user_prompt']}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                    f"{s['text']}<|im_end|>\n"
                )
            texts.append(chat_text)

        # Tokenize text
        text_inputs = tokenizer(texts, return_tensors="pt", padding=True)
        input_ids = text_inputs["input_ids"]
        attention_mask = text_inputs["attention_mask"]

        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "input_features": input_features,
            "feature_attention_mask": feature_attention_mask,
            "n_chunks": n_chunks_list,
        }

        if not self.eval_mode:
            # Build labels: mask everything except the assistant response
            labels = input_ids.clone()
            assistant_start_tokens = tokenizer.encode(
                "<|im_start|>assistant\n", add_special_tokens=False
            )
            assistant_start_len = len(assistant_start_tokens)

            for i in range(labels.size(0)):
                ids = labels[i].tolist()
                found = -1
                for j in range(len(ids) - assistant_start_len + 1):
                    if ids[j:j + assistant_start_len] == assistant_start_tokens:
                        found = j + assistant_start_len
                if found >= 0:
                    labels[i, :found] = -100
                labels[i, labels[i] == tokenizer.pad_token_id] = -100

            inputs["labels"] = labels

        # Pass through metadata
        inputs["text_answers"] = [s["text"] for s in samples]
        inputs["task"] = [s["task"] for s in samples]
        inputs["Q"] = [s["Q"] for s in samples]
        inputs["id"] = [s["id"] for s in samples]

        return inputs
