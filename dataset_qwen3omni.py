"""SFT dataset for Qwen3-Omni-30B-A3B-Instruct.

Differences from `dataset.py` (Qwen2-Audio):
- No manual 30s windowing — `Qwen3OmniMoeAudioEncoder` handles long audio internally.
- Build text manually instead of relying on `apply_chat_template`, because the template
  strips `<think>...</think>` from the last assistant message when the user content is
  multimodal (list). We need to preserve think tags for our SFT labels.
- The processor expects raw audio np.array + the text with `<|audio_pad|>` placeholder.
"""
import json
import numpy as np
import soundfile as sf
import librosa
import torch
from torch.utils.data import Dataset

# Reuse the format strings / task prefixes from the Qwen2-Audio dataset module.
from dataset import FORMAT_INSTRUCTION, TASK_PREFIX, TASK_FORMAT_INSTRUCTION


SYSTEM_PROMPT = "You are an audio analysis expert."


class Qwen3OmniDataset(Dataset):
    """SFT dataset producing the Qwen3-Omni input format.

    `processor` is the `Qwen3OmniMoeProcessor`. It accepts the assembled text
    (containing exactly one `<|audio_pad|>`) and one raw audio array per sample.
    """

    def __init__(self, ann_path, processor, max_audio_len=30, format_instruction=None):
        super().__init__()
        self.annotation = json.load(open(ann_path, "r"))["annotation"]
        self.processor = processor
        self.max_audio_len = max_audio_len  # seconds (cap to limit memory)
        self.sr = 16000
        self.eval_mode = False
        self.format_instruction = format_instruction

    def __len__(self):
        return len(self.annotation)

    def _load_audio(self, path):
        audio, sr = sf.read(path)
        if audio.ndim == 2:
            audio = audio[:, 0]
        if sr != self.sr:
            audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=self.sr)
        if len(audio) < self.sr:
            audio = np.concatenate((audio, np.zeros(self.sr - len(audio), dtype=np.float32)))
        return audio.astype(np.float32)

    def _build_user_prompt(self, task, Q=""):
        if not Q:
            return "Please describe what you hear in the audio."
        fi = self.format_instruction
        if fi == "by_task":
            prefix = TASK_PREFIX.get(task, "")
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

    def __getitem__(self, index):
        ann = self.annotation[index]
        try:
            audio = self._load_audio(ann["path"])
        except Exception as e:
            print(f"[Qwen3OmniDataset] read error {ann['path']}: {e}; skip")
            return self.__getitem__((index + 1) % len(self))

        # Optional audio concat (same field as Qwen2-Audio dataset)
        if "expand_wav" in ann:
            for p in ann["expand_wav"]:
                try:
                    extra = self._load_audio(p)
                    audio = np.concatenate((audio, np.zeros(1600, dtype=np.float32), extra))
                except Exception:
                    pass

        # Cap audio length to avoid OOM on huge files
        max_samples = self.sr * self.max_audio_len
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        text = ann["text"]
        task = ann.get("task", "audiocaption")
        Q = ann.get("Q", "")
        user_prompt = self._build_user_prompt(task, Q)

        return {
            "audio": audio,
            "text": text,
            "task": task,
            "Q": Q,
            "user_prompt": user_prompt,
            "id": ann["path"],
        }

    def _assemble_text(self, user_prompt, assistant_text=None):
        """Build the full prompt string with exactly one <|audio_pad|>.

        We construct the chat manually to preserve assistant `<think>...</think>` content
        (the official chat template would strip it for multimodal user messages).
        """
        prefix = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n"
            f"<|audio_start|><|audio_pad|><|audio_end|>{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        if assistant_text is None:
            return prefix, prefix  # eval mode: prompt only
        suffix = f"{assistant_text}<|im_end|>\n"
        full = prefix + suffix
        return full, prefix

    def collater(self, samples):
        proc = self.processor
        tok = proc.tokenizer

        full_texts, prompt_texts, audios = [], [], []
        for s in samples:
            assistant = None if self.eval_mode else s["text"]
            full_text, prompt_text = self._assemble_text(s["user_prompt"], assistant)
            full_texts.append(full_text)
            prompt_texts.append(prompt_text)
            audios.append(s["audio"])

        # Processor expands <|audio_pad|> based on audio length, mel-extracts the audio.
        inputs = proc(text=full_texts, audio=audios, return_tensors="pt", padding=True)

        # Build labels: keep tokens AFTER the assistant prefix; mask the rest.
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        if not self.eval_mode:
            # For each sample, find the assistant-prefix-end and mask everything before it.
            prefix_ids_per_sample = [
                tok(p, add_special_tokens=False)["input_ids"] for p in prompt_texts
            ]
            for i, pids in enumerate(prefix_ids_per_sample):
                ids = input_ids[i].tolist()
                # Audio token expansion changes the prefix length per sample, so we
                # locate the prompt by matching the last "<|im_start|>assistant\n" tokens.
                # That sentinel is the final 3 tokens of the prefix (im_start, "assistant", \n)
                # and is unique in our build.
                assistant_sentinel = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
                start = None
                for j in range(len(ids) - len(assistant_sentinel), -1, -1):
                    if ids[j:j + len(assistant_sentinel)] == assistant_sentinel:
                        start = j + len(assistant_sentinel)
                        break
                if start is None:
                    # Couldn't find — mask the whole sequence to skip this sample's loss
                    labels[i, :] = -100
                else:
                    labels[i, :start] = -100

        out = dict(inputs)
        out["labels"] = labels
        return out
