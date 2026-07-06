"""Quick script to show raw think outputs from GRPO checkpoints."""
import argparse, json, os, re, sys
import numpy as np
import soundfile as sf
import librosa
import torch
import random

sys.path.insert(0, os.path.dirname(__file__))
from models.model import load_model

MODEL_PATH = "/home1/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a"
SAMPLE_RATE = 16000
WINDOW_SEC  = 30

FORMAT_INSTRUCTION = (
    " First, describe the acoustic characteristics of the target sound in <think></think> tags. "
    "Then provide the answer in <answer>start to end</answer> format."
)

def load_audio(path):
    audio, sr = sf.read(path)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    if len(audio.shape) == 2:
        audio = audio[:, 0]
    return audio.astype(np.float32)

def chunk_audio(wav):
    chunk_size = SAMPLE_RATE * WINDOW_SEC
    n_chunks = max(1, (len(wav) + chunk_size - 1) // chunk_size)
    chunks = []
    for i in range(n_chunks):
        chunk = wav[i*chunk_size:(i+1)*chunk_size]
        if len(chunk) < SAMPLE_RATE:
            chunk = np.concatenate((chunk, np.zeros(SAMPLE_RATE - len(chunk), dtype=np.float32)))
        chunks.append(chunk)
    return chunks

def compute_audio_tokens(feature_extractor, chunk):
    feat = feature_extractor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="np",
                             return_attention_mask=True, padding="max_length")
    mel_len = int(feat["attention_mask"].sum())
    input_length = (mel_len - 1) // 2 + 1
    return (input_length - 2) // 2 + 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--ann", default="/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_Val/sft_val_amr_1500.json")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = {"model_path": MODEL_PATH, "lora": False, "ckpt": args.ckpt}
    model, processor = load_model(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer
    audio_token = processor.audio_token

    data = json.load(open(args.ann))
    samples = data["annotation"] if "annotation" in data else data
    random.seed(args.seed)
    samples = random.sample(samples, args.n)

    for i, s in enumerate(samples):
        if not os.path.exists(s["path"]):
            print(f"[{i+1}] SKIP (no file): {s['path']}")
            continue
        try:
            wav = load_audio(s["path"])
        except Exception as e:
            print(f"[{i+1}] SKIP (load error): {e}")
            continue

        chunks = chunk_audio(wav)
        total_tokens = sum(compute_audio_tokens(feature_extractor, c) for c in chunks)
        expanded_audio = audio_token * total_tokens
        prompt_text = s["Q"] + FORMAT_INSTRUCTION

        chat_text = (
            f"<|im_start|>system\nYou are an audio analysis expert.<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Audio 1: <|audio_bos|>{expanded_audio}<|audio_eos|>\n"
            f"{prompt_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        audio_inputs = feature_extractor(chunks, sampling_rate=SAMPLE_RATE, return_tensors="pt",
                                          return_attention_mask=True, padding="max_length")
        tokenizer.padding_side = "left"
        text_inputs = tokenizer([chat_text], return_tensors="pt", padding=True)
        tokenizer.padding_side = "right"

        inputs = {
            "input_ids":              text_inputs["input_ids"].to(device),
            "attention_mask":         text_inputs["attention_mask"].to(device),
            "input_features":         audio_inputs["input_features"].to(device),
            "feature_attention_mask": audio_inputs["attention_mask"].to(device),
            "n_chunks":               [len(chunks)],
        }

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        input_len = inputs["input_ids"].shape[1]
        raw = tokenizer.decode(out[0][input_len:], skip_special_tokens=True)

        # parse GT
        m = re.search(r'(\d+\.?\d*)\s*[-–to]\s*(\d+\.?\d*)', s["text"])
        gt = f"{m.group(1)}-{m.group(2)}" if m else "?"

        print(f"\n{'='*70}")
        print(f"[{i+1}] Q: {s['Q'][:80]}")
        print(f"     GT: {gt}s")
        print(f"     OUTPUT:\n{raw}")
