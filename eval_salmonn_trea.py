"""Vanilla SALMONN-7B baseline eval on TREA.

Loads SALMONN from /home1/irteam/avqa2/SALMONN with the public salmonn_7b_v0.pth.
Output: eval_results/baseline_salmonn/trea/
"""
import os, sys, time, json, argparse
from collections import defaultdict
import torch
import soundfile as sf
import numpy as np
from tqdm import tqdm
from transformers import WhisperFeatureExtractor

# Import TREA/TSQA helpers from Qwen2Audio-GRPO BEFORE injecting SALMONN paths
# (the Qwen dir is scrubbed from sys.path below, so load_tsqa must be bound now).
sys.path.insert(0, '/home1/irteam/Qwen2Audio-GRPO')
from eval_qwen3omni_all import parse_mcq_choice  # noqa: E402
from eval_trea import load_trea  # noqa: E402
from eval_tsqa import load_tsqa, DEFAULT_JSONL, DEFAULT_AUDIO_ROOT  # noqa: E402

# Now scrub Qwen2Audio-GRPO from sys.path and any cached `models` package
# so SALMONN's local "models/" wins on import.
_QWEN_DIR = '/home1/irteam/Qwen2Audio-GRPO'
sys.path = [p for p in sys.path if p not in (_QWEN_DIR, '', '.')]
for _m in list(sys.modules):
    if _m == 'models' or _m.startswith('models.'):
        del sys.modules[_m]
SALMONN_REPO = "/home1/irteam/avqa2/SALMONN"
sys.path.insert(0, SALMONN_REPO)
os.chdir(SALMONN_REPO)  # SALMONN expects this for prompt paths

from models.salmonn import SALMONN  # noqa: E402


MODEL_CFG = dict(
    llama_path  = "/dev/shm/audioground_models/salmonn-7b-llama-merged",
    whisper_path= "/dev/shm/audioground_models/whisper-large-v3",
    beats_path  = "/dev/shm/audioground_models/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt",
    ckpt        = "/home1/irteam/avqa2/SALMONN/ckpts/salmonn_7b_v0.pth",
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

OUT_DIR = "/home1/irteam/Qwen2Audio-GRPO/eval_results/baseline_salmonn/trea"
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
    audio = audio[: sr * 30]  # truncate to 30s
    spectrogram = wav_processor(audio, sampling_rate=sr, return_tensors="pt")["input_features"]
    samples = {
        "spectrogram": spectrogram.to(device),
        "raw_wav": torch.from_numpy(audio.astype(np.float32)).unsqueeze(0).to(device),
        "padding_mask": torch.zeros(len(audio), dtype=torch.bool).unsqueeze(0).to(device),
    }
    return samples


def _run_salmonn(model, wav_processor, device, ap, question):
    """Inline SALMONN inference (mirrors the TREA path): prepare_sample + generate."""
    prompt = [PROMPT_TEMPLATE.format(question)]
    samples = prepare_sample(ap, wav_processor, device)
    with torch.cuda.amp.autocast(dtype=torch.float16):
        out = model.generate(samples, GEN_CFG, prompts=prompt)
    return out[0] if out else ""


def eval_trea(model, wav_processor, device, out_dir):
    os.makedirs(out_dir, exist_ok=True)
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
            try:
                out_text = _run_salmonn(model, wav_processor, device, ap, question)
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
        json.dump(sub_results, open(os.path.join(out_dir, f"{sub}_results.json"), 'w'), indent=2)
        print(f"  [{sub}] n={n}, acc={acc:.4f}, no_match={no_match}", flush=True)

    total_n = sum(s['n'] for s in per_summary.values())
    total_correct = sum(int(s['acc'] * s['n']) for s in per_summary.values())
    overall = total_correct / total_n if total_n > 0 else 0.0
    summary = {**per_summary, "overall": {"n": total_n, "acc": overall}}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), 'w'), indent=2)
    json.dump(all_results, open(os.path.join(out_dir, "all_results.json"), 'w'), indent=2)
    print(f"  === SALMONN TREA overall: {overall*100:.2f}% ===", flush=True)


def eval_tsqa(model, wav_processor, device, out_dir):
    print(f"\n[{time.strftime('%H:%M:%S')}] === TSQA ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    samples = load_tsqa(DEFAULT_JSONL, DEFAULT_AUDIO_ROOT)
    print(f"  {len(samples)} samples", flush=True)
    correct, n, no_match = 0, 0, 0
    by_type = defaultdict(lambda: {"correct": 0, "n": 0, "no_match": 0})
    results = []
    for s in tqdm(samples, desc="TSQA"):
        ap = s.get('audio_path')
        if not ap or not os.path.exists(ap):
            continue
        choices = s['choices']
        gt_idx = s['correct_idx']
        qt = s.get('subtask', '?')
        choices_str = "\n".join([f"- {c}" for c in choices])
        question = (f"{s['question']}\nOptions:\n{choices_str}\n"
                    f"Choose the most appropriate answer. Output ONLY the chosen text in <answer>...</answer>.")
        try:
            out_text = _run_salmonn(model, wav_processor, device, ap, question)
            pred_idx = parse_mcq_choice(out_text, choices)
            if pred_idx == -1:
                no_match += 1; by_type[qt]['no_match'] += 1
            elif pred_idx == gt_idx:
                correct += 1; by_type[qt]['correct'] += 1
            by_type[qt]['n'] += 1
            n += 1
            results.append({
                "question": s['question'], "gt_idx": gt_idx, "pred_idx": pred_idx,
                "raw_output": out_text, "correct": pred_idx == gt_idx,
                "question_type": qt,
            })
        except Exception as e:
            print(f"  ERR: {e}", flush=True)

    overall_acc = correct / n if n > 0 else 0.0
    by = {qt: {"n": v['n'], "acc": v['correct'] / max(v['n'], 1), "no_match": v['no_match']}
          for qt, v in sorted(by_type.items())}
    summary = {"overall_acc": overall_acc, "n": n, "no_match": no_match, "by_type": by}
    json.dump(results, open(os.path.join(out_dir, "tsqa_results.json"), 'w'), indent=2)
    json.dump(summary, open(os.path.join(out_dir, "tsqa_summary.json"), 'w'), indent=2)
    print(f"  === SALMONN TSQA overall: {overall_acc*100:.2f}% (n={n}, no_match={no_match}) ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsqa", action="store_true",
                        help="Run TSQA instead of TREA (output -> OUT_DIR/../tsqa).")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda")
    print(f"[{time.strftime('%H:%M:%S')}] Loading SALMONN...", flush=True)
    t0 = time.time()
    model = SALMONN.from_config(MODEL_CFG)
    model.to(device).eval()
    wav_processor = WhisperFeatureExtractor.from_pretrained(MODEL_CFG["whisper_path"])
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    if args.tsqa:
        tsqa_out = os.path.join(os.path.dirname(OUT_DIR), "tsqa")
        eval_tsqa(model, wav_processor, device, tsqa_out)
    else:
        eval_trea(model, wav_processor, device, OUT_DIR)


if __name__ == "__main__":
    main()
