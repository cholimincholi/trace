"""Self-contained SALMONN TREA eval — runs under the `salmonn-eval` conda env
(transformers 4.35.2). Does NOT import the Qwen2Audio / Qwen3Omni stuff so it
plays nicely with the older transformers.

Usage:
  CUDA_VISIBLE_DEVICES=N conda run --no-capture-output -n salmonn-eval \
    python eval_salmonn_trea_standalone.py \
      --variant 7b      # or 13b
      --output-dir eval_results/baseline_salmonn   # or baseline_salmonn13b
"""
import os, re, sys, json, csv, argparse, time
import numpy as np
import soundfile as sf
import librosa
import torch
from tqdm import tqdm
from collections import Counter

TREA_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA/TREA_dataset"
TREA_AUDIO_ROOT = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA"
SR_TARGET = 16000

PROMPT_TEMPLATE = "USER: <Speech><SpeechHere></Speech> {}\nASSISTANT:"
GEN_CFG = {
    "max_new_tokens": 200, "num_beams": 1, "do_sample": False,
    "min_length": 1, "temperature": 1.0, "top_p": 0.9,
    "repetition_penalty": 1.0, "length_penalty": 1.0,
}


# ── parsing helpers (no Qwen deps) ────────────────────────────────────────────
def _normalize(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def parse_mcq_choice(text, choices):
    """Find which choice the model picked. Returns idx or -1."""
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if m:
        text = m.group(1)
    t = _normalize(text)
    if not t:
        return -1
    # exact normalized match
    for i, c in enumerate(choices):
        if _normalize(c) == t:
            return i
    # contains
    matches = []
    for i, c in enumerate(choices):
        nc = _normalize(c)
        if nc and (nc in t or t in nc):
            matches.append((i, len(nc)))
    if matches:
        matches.sort(key=lambda x: -x[1])
        return matches[0][0]
    return -1


def load_trea(subtask):
    csv_path = os.path.join(TREA_DIR, subtask, f"{subtask}.csv")
    samples = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            choices = [row["optionA"], row["optionB"], row["optionC"], row["optionD"]]
            correct_letter = row["correct"].strip().upper()
            correct_idx = ord(correct_letter) - ord("A")
            samples.append({
                "id": row["id"], "subtask": subtask, "question": row["question"],
                "choices": choices,
                "correct_idx": correct_idx,
                "correct_text": choices[correct_idx],
                "audio_path": os.path.join(TREA_AUDIO_ROOT, row["audio_path"]),
            })
    return samples


# ── SALMONN load (uses /home1/irteam/avqa2/SALMONN repo) ─────────────────────
SALMONN_REPO = "/home1/irteam/avqa2/SALMONN"


def load_salmonn(variant):
    sys.path.insert(0, SALMONN_REPO)
    os.chdir(SALMONN_REPO)
    from models.salmonn import SALMONN  # noqa: E402
    from transformers import WhisperFeatureExtractor

    if variant == "7b":
        cfg = dict(
            llama_path="/dev/shm/audioground_models/salmonn-7b-llama-merged",
            whisper_path="/dev/shm/audioground_models/whisper-large-v3",
            beats_path="/dev/shm/audioground_models/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt",
            ckpt="/home1/irteam/avqa2/SALMONN/ckpts/salmonn_7b_v0.pth",
            lora_rank=8, lora_alpha=32,
        )
    elif variant == "13b":
        cfg = dict(
            llama_path="/home1/irteam/.cache/huggingface/hub/models--lmsys--vicuna-13b-v1.5/snapshots/c8327bf999adbd2efe2e75f6509fa01436100dc2",
            whisper_path="/dev/shm/audioground_models/whisper-large-v3",
            beats_path="/dev/shm/audioground_models/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt",
            ckpt="/home1/irteam/avqa2/SALMONN/ckpts/salmonn_v1.pth",
            lora_rank=8, lora_alpha=32,
        )
    else:
        raise ValueError(variant)

    cfg.update(dict(
        freeze_whisper=True, freeze_beats=True,
        use_speech_Qformer=True, freeze_speech_QFormer=False,
        window_level_Qformer=True, num_speech_query_token=1,
        second_per_window=0.333333, second_stride=0.333333,
        speech_llama_proj_model="", freeze_speech_llama_proj=False,
        lora=True, lora_dropout=0.1,
        multi_prompt=True, prompt_path="prompts/train_prompt.json",
        prompt_template="USER: {}\nASSISTANT:",
        max_txt_len=300, end_sym="</s>",
        low_resource=False, device_8bit=0,
    ))
    model = SALMONN.from_config(cfg)
    model.to("cuda").eval()
    wav_proc = WhisperFeatureExtractor.from_pretrained(cfg["whisper_path"])
    return model, wav_proc


def prepare_sample(wav_path, wav_processor, device):
    """Like SALMONN's `utils.prepare_one_sample`, but resample to 16 kHz when
    needed (transformers 4.35's WhisperFeatureExtractor rejects non-16k audio
    instead of resampling internally).
    """
    audio, sr = sf.read(wav_path)
    if len(audio.shape) == 2:
        audio = audio[:, 0]
    if sr != SR_TARGET:
        # keep float64 to match utils.prepare_one_sample's tensor dtype
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR_TARGET)
        sr = SR_TARGET
    if len(audio) < sr:
        sil = np.zeros(sr - len(audio), dtype=float)
        audio = np.concatenate((audio, sil), axis=0)
    audio = audio[: sr * 30]
    spectrogram = wav_processor(audio, sampling_rate=sr, return_tensors="pt")["input_features"]
    return {
        "spectrogram": spectrogram.to(device),
        "raw_wav": torch.from_numpy(audio).unsqueeze(0).to(device),  # float64
        "padding_mask": torch.zeros(len(audio), dtype=torch.bool).unsqueeze(0).to(device),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["7b", "13b"], required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"[{time.strftime('%H:%M:%S')}] Loading SALMONN-{args.variant}...", flush=True)
    t0 = time.time()
    model, wav_proc = load_salmonn(args.variant)
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    subtasks = ["order", "count", "duration"]
    all_results, per_summary = [], {}
    for sub in subtasks:
        ann = load_trea(sub)
        correct, n, no_match = 0, 0, 0
        sub_results = []
        for s in tqdm(ann, desc=f"TREA {sub}"):
            ap_ = s["audio_path"]
            if not os.path.exists(ap_):
                continue
            choices = s["choices"]
            choices_str = "\n".join(f"- {c}" for c in choices)
            question = (f"{s['question']}\nOptions:\n{choices_str}\n"
                        "Choose the most appropriate answer. "
                        "Output ONLY the chosen text in <answer>...</answer>.")
            prompt = [PROMPT_TEMPLATE.format(question)]
            try:
                samples = prepare_sample(ap_, wav_proc, "cuda")
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    out = model.generate(samples, GEN_CFG, prompts=prompt)
                out_text = out[0] if out else ""
                pred_idx = parse_mcq_choice(out_text, choices)
                if pred_idx == -1:
                    no_match += 1
                elif pred_idx == s["correct_idx"]:
                    correct += 1
                n += 1
                sub_results.append({
                    "subtask": sub, "Q": s["question"],
                    "gt_idx": s["correct_idx"], "pred_idx": pred_idx,
                    "raw_output": out_text, "correct": pred_idx == s["correct_idx"],
                })
            except Exception as e:
                print(f"  ERR: {e}", flush=True)
        acc = correct / n if n else 0.0
        per_summary[sub] = {"n": n, "acc": acc, "no_match": no_match}
        all_results.extend(sub_results)
        json.dump(sub_results, open(os.path.join(out_dir, f"{sub}_results.json"), "w"), indent=2)
        print(f"  [{sub}] n={n}, acc={acc:.4f}, no_match={no_match}", flush=True)

    total_n = sum(s["n"] for s in per_summary.values())
    total_correct = sum(int(s["acc"] * s["n"]) for s in per_summary.values())
    overall = total_correct / total_n if total_n else 0.0
    summary = {**per_summary, "overall": {"n": total_n, "acc": overall}}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    json.dump(all_results, open(os.path.join(out_dir, "all_results.json"), "w"), indent=2)
    print(f"  === SALMONN-{args.variant} TREA overall: {overall*100:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
