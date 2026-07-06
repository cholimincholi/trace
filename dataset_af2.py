"""SFT dataset for Audio Flamingo 2 (3B).

Key differences vs `dataset.py` (Qwen2-Audio):
- Audio chunking is **AF2-style**: 12 windows × 10 s at 16 kHz, no overlap. The
  number of windows depends on actual audio length; shorter clips use fewer
  windows. We expose per-sample `n_chunks` so the collator can pad to the batch
  max.
- Text built **manually**: `<audio>{user_prompt}{sep}{assistant_text}{eoc}` —
  AF2's tokenizer has special tokens `<audio>`, `<SEP>`, `<|endofchunk|>`.
  Audio conditioning attaches *after* the `<audio>` token via cross-attention.
- Labels mask everything up to and including the `<SEP>` token.

The returned batch keys mirror the Qwen2-Audio dataset so the trainer doesn't
need to know which architecture it is talking to:
  input_ids, attention_mask, input_features, feature_attention_mask, n_chunks, labels
"""
import json, os
import numpy as np
import soundfile as sf
import librosa
import torch
from torch.utils.data import Dataset

from dataset import FORMAT_INSTRUCTION, TASK_PREFIX, TASK_FORMAT_INSTRUCTION


SR_TARGET = 16000


class AF2Dataset(Dataset):
    """SFT dataset for Audio Flamingo 2 (3B)."""

    def __init__(self, ann_path, processor, format_instruction=None):
        super().__init__()
        self.annotation = json.load(open(ann_path, "r"))["annotation"]
        self.processor = processor                # AF2Processor (has tokenizer + clap_config)
        self.tokenizer = processor.tokenizer
        clap_config = processor.clap_config
        self.window_length_s = float(clap_config["window_length"])  # 10.0
        self.window_overlap_s = float(clap_config["window_overlap"])  # 0.0
        self.max_num_window = int(clap_config["max_num_window"])     # 12
        self.window_length = int(self.window_length_s * SR_TARGET)
        self.window_overlap = int(self.window_overlap_s * SR_TARGET)
        self.eval_mode = False
        self.format_instruction = format_instruction

    def __len__(self):
        return len(self.annotation)

    def _load_audio(self, path):
        audio, sr = sf.read(path)
        if audio.ndim == 2:
            audio = audio[:, 0]
        if sr != SR_TARGET:
            audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SR_TARGET)
        if len(audio) < SR_TARGET:
            audio = np.concatenate((audio, np.zeros(SR_TARGET - len(audio), dtype=np.float32)))
        # Normalize to [-1, 1]
        if audio.max() > 1 or audio.min() < -1:
            audio = audio / max(abs(audio.max()), abs(audio.min()))
        return audio.astype(np.float32)

    def _chunk_audio(self, audio):
        """Slice into up to `max_num_window` windows of `window_length` samples."""
        T = len(audio)
        wl = self.window_length
        wo = self.window_overlap

        if T <= wl:
            num_windows = 1
            full_length = wl
        else:
            # max possible windows constrained by max_num_window
            max_full = self.max_num_window * wl - (self.max_num_window - 1) * wo
            if T >= max_full:
                num_windows = self.max_num_window
                full_length = max_full
            else:
                num_windows = 1 + int(np.ceil((T - wl) / float(wl - wo))) if wl != wo else 1
                full_length = num_windows * wl - (num_windows - 1) * wo

        if full_length > T:
            audio = np.concatenate([audio, np.zeros(full_length - T, dtype=np.float32)])

        chunks = []
        for i in range(num_windows):
            start = i * (wl - wo)
            chunks.append(audio[start:start + wl])
        return np.stack(chunks, axis=0)  # (num_windows, wl)

    def _build_user_prompt(self, task, Q=""):
        if not Q:
            return "Please describe what you hear in the audio."
        fi = self.format_instruction
        if fi == "by_task":
            prefix = TASK_PREFIX.get(task, "")
            instr = TASK_FORMAT_INSTRUCTION.get(task, FORMAT_INSTRUCTION)
            parts = []
            if prefix: parts.append(prefix)
            parts.append(Q)
            if instr: parts.append(instr)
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
            print(f"[AF2Dataset] read error {ann['path']}: {e}; skip")
            return self.__getitem__((index + 1) % len(self))

        if "expand_wav" in ann:
            for p in ann["expand_wav"]:
                try:
                    extra = self._load_audio(p)
                    audio = np.concatenate((audio, np.zeros(1600, dtype=np.float32), extra))
                except Exception:
                    pass

        chunks = self._chunk_audio(audio)
        text = ann["text"]
        task = ann.get("task", "audiocaption")
        Q = ann.get("Q", "")
        user_prompt = self._build_user_prompt(task, Q)

        return {
            "audio_chunks": chunks,            # (num_windows, wl)
            "n_chunks": chunks.shape[0],
            "text": text,
            "task": task,
            "Q": Q,
            "user_prompt": user_prompt,
            "id": ann["path"],
        }

    def _assemble_text(self, user_prompt, assistant_text=None):
        """Build AF2-style chat text: `<audio>{prompt}{sep}{response}{eoc}`."""
        # AF2's inference.py uses: `<audio>{lowercased prompt}{sep_token}`
        # for eval; for SFT we append the assistant response + endofchunk.
        prefix = f"<audio>{user_prompt}{self.tokenizer.sep_token}"
        if assistant_text is None:
            return prefix, prefix
        # Append assistant text + endofchunk
        suffix = f"{assistant_text}<|endofchunk|>"
        return prefix + suffix, prefix

    def collater(self, samples):
        tok = self.tokenizer
        full_texts, prompt_texts = [], []
        n_chunks_list = []
        all_chunks = []
        for s in samples:
            assistant = None if self.eval_mode else s["text"]
            ft, pt = self._assemble_text(s["user_prompt"], assistant)
            full_texts.append(ft)
            prompt_texts.append(pt)
            n_chunks_list.append(s["n_chunks"])
            all_chunks.append(s["audio_chunks"])

        # Tokenize (right pad so labels align easily)
        tok.padding_side = "right"
        text_inputs = tok(full_texts, return_tensors="pt", padding=True)
        input_ids = text_inputs["input_ids"]
        attention_mask = text_inputs["attention_mask"]

        # Audio: concatenate all chunks flat; the wrapper will re-stack with n_chunks
        # flat shape (sum_n_chunks, window_length)
        flat = np.concatenate(all_chunks, axis=0)
        input_features = torch.from_numpy(flat).float()

        # Labels: mask everything up to (and including) <SEP> for each sample
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        sep_id = tok.sep_token_id
        for i in range(input_ids.shape[0]):
            seq = input_ids[i].tolist()
            # find last <SEP>
            try:
                sep_pos = len(seq) - 1 - seq[::-1].index(sep_id)
            except ValueError:
                sep_pos = -1
            if sep_pos >= 0:
                labels[i, :sep_pos + 1] = -100
            else:
                labels[i, :] = -100  # could not find SEP; drop sample loss

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "input_features": input_features,       # flat (sum_n_chunks, wl)
            "feature_attention_mask": torch.ones_like(input_features[..., :1]).squeeze(-1),  # unused
            "n_chunks": n_chunks_list,
            "labels": labels,
        }
