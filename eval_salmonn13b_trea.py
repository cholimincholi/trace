"""Vanilla SALMONN-13B (official: Vicuna-13B + salmonn_v1.pth) baseline eval on TREA.

Output: eval_results/baseline_salmonn13b/trea/
"""
import os, sys, time, json
import torch
import soundfile as sf
import numpy as np
from tqdm import tqdm
from transformers import WhisperFeatureExtractor

sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO')
from eval_qwen3omni_all import parse_mcq_choice  # noqa: E402
from eval_trea import load_trea  # noqa: E402

# scrub Qwen2Audio-GRPO from path and any cached `models`
_QWEN_DIR = '/home1/irteam/Qwen2Audio-GRPO'
sys.path = [p for p in sys.path if p not in (_QWEN_DIR, '', '.')]
for _m in list(sys.modules):
    if _m == 'models' or _m.startswith('models.'):
        del sys.modules[_m]
SALMONN_REPO = "/home1/irteam/avqa2/SALMONN"
sys.path.insert(0, SALMONN_REPO)
os.chdir(SALMONN_REPO)

from models.salmonn import SALMONN  # noqa: E402

VICUNA_13B = "/home1/irteam/.cache/huggingface/hub/models--lmsys--vicuna-13b-v1.5/snapshots/c8327bf999adbd2efe2e75f6509fa01436100dc2"

MODEL_CFG = dict(
    llama_path  = VICUNA_13B,
    whisper_path= "/dev/shm/audioground_models/whisper-large-v3",
    beats_path  = "/dev/shm/audioground_models/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt",
    ckpt        = "/home1/irteam/avqa2/SALMONN/ckpts/salmonn_v1.pth",
    freeze_whisper=True, freeze_beats=True,
    use_speech_Qformer=True, freeze_speech_QFormer=False,
    window_level_Qformer=True, num_speech_query_token=1,
    second_per_window=0.333333, second_stride=0.333333,
    speech_llama_proj_model="", freeze_speech_llama_proj=False,
    lora=True, lora_rank=8, lora_alpha=32, lora_dropout=0.1,
    multi_prompt=True, prompt_path="prompts/train_prompt.json",
    prompt_template="USER: {}\nASSISTANT:",
    max_txt_len=300, end_sym="</s>",
    low_resource=False, device_8bit=0,
)

PROMPT_TEMPLATE = "USER: <Speech><SpeechHere></Speech> {}\nASSISTANT:"
GEN_CFG = {
    "max_new_tokens": 200, "num_beams": 1, "do_sample": False,
    "min_length": 1, "temperature": 1.0, "top_p": 0.9,
    "repetition_penalty": 1.0, "length_penalty": 1.0,
}

OUT_DIR = "/home1/irteam/Qwen2Audio-GRPO/eval_results/baseline_salmonn13b/trea"
SR_TARGET = 16000


def prepare_sample(wav_path, wav_processor, device):
    audio, sr = sf.read(wav_path)
    if len(audio.shape) == 2:
        audio = audio[:, 0]
    if sr != SR_TARGET:
        import librosa
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SR_TARGET)
        sr = SR_TARGET
    if len(audio) < sr:
        audio = np.concatenate((audio, np.zeros(sr - len(audio), dtype=audio.dtype)))
    audio = audio[: sr * 30]
    spectrogram = wav_processor(audio, sampling_rate=sr, return_tensors="pt")["input_features"]
    samples = {
        "spectrogram": spectrogram.to(device),
        "raw_wav": torch.from_numpy(audio.astype(np.float32)).unsqueeze(0).to(device),
        "padding_mask": torch.zeros(len(audio), dtype=torch.bool).unsqueeze(0).to(device),
    }
    return samples


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda")
    print(f"[{time.strftime('%H:%M:%S')}] Loading SALMONN-13B (Vicuna-13B + salmonn_v1.pth)...", flush=True)
    t0 = time.time()
    model = SALMONN.from_config(MODEL_CFG)
    model.to(device).eval()
    wav_processor = WhisperFeatureExtractor.from_pretrained(MODEL_CFG["whisper_path"])
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    subtasks = ["order", "count", "duration"]
    all_results, per_summary = [], {}
    for sub in subtasks:
        ann = load_trea(sub)
        correct, n, no_match = 0, 0, 0
        sub_results = []
        for s in tqdm(ann, desc=f"TREA {sub}"):
            ap = s.get('audio_path')
            if not ap or not os.path.exists(ap):
                continue
            choices = s['choices']
            choices_str = "\n".join([f"- {c}" for c in choices])
            question = (f"{s['question']}\nOptions:\n{choices_str}\n"
                        f"Choose the most appropriate answer. Output ONLY the chosen text in <answer>...</answer>.")
            prompt = [PROMPT_TEMPLATE.format(question)]
            try:
                samples = prepare_sample(ap, wav_processor, device)
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    out = model.generate(samples, GEN_CFG, prompts=prompt)
                out_text = out[0] if out else ""
                pred_idx = parse_mcq_choice(out_text, choices)
                if pred_idx == -1:
                    no_match += 1
                elif pred_idx == s['correct_idx']:
                    correct += 1
                n += 1
                sub_results.append({
                    "subtask": sub, "Q": s['question'],
                    "gt_idx": s['correct_idx'], "pred_idx": pred_idx,
                    "raw_output": out_text, "correct": pred_idx == s['correct_idx'],
                })
            except Exception as e:
                print(f"  ERR: {e}", flush=True)
        acc = correct / n if n > 0 else 0.0
        per_summary[sub] = {"n": n, "acc": acc, "no_match": no_match}
        all_results.extend(sub_results)
        json.dump(sub_results, open(os.path.join(OUT_DIR, f"{sub}_results.json"), 'w'), indent=2)
        print(f"  [{sub}] n={n}, acc={acc:.4f}, no_match={no_match}", flush=True)

    total_n = sum(s['n'] for s in per_summary.values())
    total_correct = sum(int(s['acc'] * s['n']) for s in per_summary.values())
    overall = total_correct / total_n if total_n > 0 else 0.0
    summary = {**per_summary, "overall": {"n": total_n, "acc": overall}}
    json.dump(summary, open(os.path.join(OUT_DIR, "summary.json"), 'w'), indent=2)
    json.dump(all_results, open(os.path.join(OUT_DIR, "all_results.json"), 'w'), indent=2)
    print(f"  === SALMONN-13B TREA overall: {overall*100:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
