"""
Generate AVQA reasoning using base Qwen2-Audio-Instruct.

Usage:
    CUDA_VISIBLE_DEVICES=0 python generate_avqa_reasoning.py \
        --output _DATASETS/avqa_captioning/reasoning_all.json \
        --batch_size 32
"""

import argparse
import json
import os
import re

import numpy as np
import soundfile as sf
import librosa
import torch
from tqdm import tqdm
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor

MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"
SAMPLE_RATE = 16000


def load_audio(path):
    audio, sr = sf.read(path)
    if len(audio.shape) == 2:
        audio = audio[:, 0]
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


def clean_timestamps(text):
    text = re.sub(r'\s*\(?\d+\.?\d*\s*[-–]\s*\d+\.?\d*\)?\s*', ' ', text)
    text = re.sub(r'\s*\(?\d+\.?\d*\s*(to|minutes?|seconds?)\s*\d*\.?\d*\s*\)?\s*', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def build_prompt(sample):
    choices = sample["multi_choice"]
    gt_idx = sample["answer"]
    gt_letter = chr(65 + gt_idx)
    gt_answer = choices[gt_idx]
    choices_str = "\n".join(f"({chr(65+i)}) {c}" for i, c in enumerate(choices))

    mode = os.environ.get("PROMPT_MODE", "reasoning")
    if mode == "description":
        return (
            "Listen to this audio and describe what you hear in detail. "
            "Focus on identifying sound sources and their characteristics, "
            "the likely setting or location, any actions or events happening, "
            "and who or what might be producing the sounds. "
            "Write 3-5 sentences. Do not include any timestamps."
        )
    elif mode == "hint_description":
        return (
            f"Listen to this audio and describe what you hear in detail. "
            f"Focus on identifying sound sources and their characteristics, "
            f"the likely setting or location, any actions or events happening, "
            f"and who or what might be producing the sounds. "
            f"Write 3-5 sentences. Do not include any timestamps.\n\n"
            f"Hint: The answer to \"{sample['question_text']}\" is \"{gt_answer}\"."
        )
    else:
        return (
            f"Given the following question and answer about this audio:\n"
            f"Question: {sample['question_text']}\n"
            f"Answer: {gt_answer}\n\n"
            f"Listen to this audio and describe what you hear that supports this answer. "
            f"Focus on identifying the relevant sound sources, their characteristics, "
            f"and how they relate to the answer. Write 3-5 sentences. Do not include any timestamps."
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann_path", default="/home/irteam/Qwen2Audio-GRPO/_DATASETS/AVQA_git/train_r1aqa_line.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    args = parser.parse_args()

    print("Loading model...")
    model = Qwen2AudioForConditionalGeneration.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    model.cuda().eval()
    print("Model loaded")

    # Load data
    avqa_dir = os.path.dirname(args.ann_path)
    data = []
    with open(args.ann_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    d = json.loads(line)
                    ap = d["audio_path"].lstrip("./")
                    if ap.startswith("Joysw909/AVQA/"):
                        ap = ap[len("Joysw909/AVQA/"):]
                    d["audio_path"] = os.path.join(avqa_dir, ap)
                    if os.path.exists(d["audio_path"]):
                        data.append(d)
                except:
                    pass
    if args.end > 0:
        data = data[args.start:args.end]
    elif args.start > 0:
        data = data[args.start:]
    print(f"Processing {len(data)} samples (start={args.start}, end={args.end})")

    # Process in batches
    results = []
    for start in tqdm(range(0, len(data), args.batch_size), desc="Generating"):
        batch = data[start:start + args.batch_size]

        audios = []
        texts = []
        metas = []

        for sample in batch:
            try:
                audio = load_audio(sample["audio_path"])
            except:
                audio = np.zeros(SAMPLE_RATE, dtype=np.float32)

            audios.append(audio)
            prompt = build_prompt(sample)

            conversation = [
                {"role": "system", "content": "You are an audio analysis expert."},
                {"role": "user", "content": [
                    {"type": "audio", "audio_url": sample["audio_path"]},
                    {"type": "text", "text": prompt},
                ]},
            ]
            text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            texts.append(text)

            gt_letter = chr(65 + sample["answer"])
            metas.append({
                "id": sample["id"],
                "question": sample["question_text"],
                "choices": sample["multi_choice"],
                "gt_idx": sample["answer"],
                "gt_answer": f"({gt_letter}) {sample['multi_choice'][sample['answer']]}",
                "audio_path": sample["audio_path"],
            })

        inputs = processor(text=texts, audio=audios, return_tensors="pt", padding=True, sampling_rate=SAMPLE_RATE)
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            generated_ids = model.generate(**inputs, max_new_tokens=300, do_sample=False)

        input_len = inputs["input_ids"].shape[1]
        new_ids = generated_ids[:, input_len:]
        outputs = processor.batch_decode(new_ids, skip_special_tokens=True)

        for meta, text in zip(metas, outputs):
            meta["reasoning"] = clean_timestamps(text)
            results.append(meta)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(results)} to {args.output}")


if __name__ == "__main__":
    main()
